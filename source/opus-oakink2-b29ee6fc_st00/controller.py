"""Controller: plays back the retargeted plan with pose-servo feedforward compensation."""

import numpy as np
import mujoco

from retarget_ik import quat_mul, quat_to_mat, mat_to_quat


def quat_log(q):
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    v = q[1:]
    s = np.linalg.norm(v)
    if s < 1e-12:
        return 2 * v
    return 2 * np.arctan2(s, q[0]) * v / s


def quat_exp(r):
    a = np.linalg.norm(r)
    if a < 1e-12:
        return np.array([1.0, *(r / 2)])
    return np.concatenate([[np.cos(a / 2)], np.sin(a / 2) * r / a])


def make_continuous(q):
    q = q.copy()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return q


def smooth(x, k):
    """Centered moving average along axis 0 with edge padding (k odd)."""
    if k <= 1:
        return x
    pad = k // 2
    xp = np.concatenate([np.repeat(x[:1], pad, 0), x, np.repeat(x[-1:], pad, 0)])
    c = np.cumsum(np.concatenate([np.zeros((1,) + x.shape[1:]), xp]), axis=0)
    return (c[k:] - c[:-k]) / k


class WristFeedforward:
    """Compensate the pose servo (spring-damper on the wrist carriage) with inverse dynamics.

    servo force  F = kp (x_target - x) - kd v   =>  x_target = x_ref + (M a_ref + kd v_ref) / kp
    and similarly for the rotation with the rotational inertia.
    """

    def __init__(self, servo, mass, inertia, dt, smooth_k=5):
        self.kp_t, self.kd_t = servo["kp_translation"], servo["kd_translation"]
        self.kp_r, self.kd_r = servo["kp_rotation"], servo["kd_rotation"]
        self.mass, self.inertia, self.dt, self.k = mass, inertia, dt, smooth_k

    def targets(self, poses):
        dt = self.dt
        p = smooth(poses[:, :3], self.k)
        q = make_continuous(poses[:, 3:])
        v = np.gradient(p, dt, axis=0)
        a = np.gradient(smooth(v, self.k), dt, axis=0)
        # world angular velocity from consecutive quaternions
        w = np.zeros((len(q), 3))
        for i in range(len(q) - 1):
            w[i] = quat_log(quat_mul(q[i + 1], q[i] * np.array([1, -1, -1, -1]))) / dt
        w[-1] = w[-2]
        w = 0.5 * (w + np.vstack([w[:1], w[:-1]]))  # centered
        w = smooth(w, self.k)
        al = np.gradient(smooth(w, self.k), dt, axis=0)
        out = np.zeros_like(poses)
        out[:, :3] = poses[:, :3] + (self.mass * a + self.kd_t * v) / self.kp_t
        for i in range(len(q)):
            tau = self.inertia * al[i] + self.kd_r * w[i]
            out[i, 3:] = quat_mul(quat_exp(tau / self.kp_r), q[i])
        return out


def servo_body_inertia(model, body_name):
    b = model.body(body_name).id
    mass = float(model.body_subtreemass[b])
    inertia = float(model.body_inertia[b].mean())
    return mass, inertia
