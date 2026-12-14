"""Turn the per-frame IK solution into a dense open-loop command plan.

* wrist: reference pose + servo feed-forward so the spring-damper pose servo (kp, kd, carried mass/inertia)
  reproduces the planned motion: target = p + (M a + kd v) / kp, and likewise for orientation.
* fingers: IK angles plus an optional contact-gated 'squeeze' closure while the human fingertips touch
  the object (gives grip force with the weak finger position servos).
"""
import numpy as np
import mujoco

from retarget import quat_mul, axis_angle_quat


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_log(q):
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    s = np.linalg.norm(q[1:])
    if s < 1e-12:
        return np.zeros(3)
    return 2 * np.arctan2(s, q[0]) * q[1:] / s


def slerp(a, b, t):
    if np.dot(a, b) < 0:
        b = -b
    return quat_mul(a, axis_angle_quat(t * quat_log(quat_mul(quat_conj(a), b))))


def smooth(x, k):
    if k <= 1:
        return x
    pad = np.concatenate([np.repeat(x[:1], k, 0), x, np.repeat(x[-1:], k, 0)])
    ker = np.ones(k) / k
    out = np.stack([np.convolve(pad[:, i], ker, mode="same") for i in range(x.shape[1])], 1)
    return out[k:-k]


def continuous_quats(q):
    q = q.copy()
    for t in range(1, len(q)):
        if np.dot(q[t], q[t - 1]) < 0:
            q[t] = -q[t]
    return q


def resample(times, ref_t, wrist, fingers):
    """Linear position / slerp orientation / linear fingers at `times`."""
    idx = np.clip(np.searchsorted(ref_t, times) - 1, 0, len(ref_t) - 2)
    a = np.clip((times - ref_t[idx]) / (ref_t[idx + 1] - ref_t[idx]), 0, 1)
    pos = wrist[idx, :3] * (1 - a)[:, None] + wrist[idx + 1, :3] * a[:, None]
    quat = np.stack([slerp(wrist[i, 3:], wrist[i + 1, 3:], s) for i, s in zip(idx, a)])
    fing = fingers[idx] * (1 - a)[:, None] + fingers[idx + 1] * a[:, None]
    return pos, quat, fing


def hand_mass_inertia(model, side):
    """Total mass and (approximate isotropic) rotational inertia carried by one pose servo."""
    root = model.body(f"{side}_wrist_carriage").id
    ids = [b for b in range(model.nbody) if _is_desc(model, b, root)]
    mass = float(model.body_mass[ids].sum())
    inertia = float(model.body_inertia[root].mean()) + float(model.body_inertia[ids[1:]].sum(1).mean() / 3 * 2)
    return mass, inertia


def _is_desc(model, b, root):
    while b > 0:
        if b == root:
            return True
        b = model.body_parentid[b]
    return False


def build_plan(model, servos, ref_t, ik, control_dt, ff_gain=1.0, smooth_k=3, squeeze=None):
    """ik: {side: (wrist (T,7), fingers (T,22))}. Returns times and {side: (pose (N,7), fingers (N,22))}."""
    times = np.arange(0.0, ref_t[-1] + 1e-9, control_dt)
    plan = {}
    for side, (wrist, fingers) in ik.items():
        wrist = wrist.copy()
        wrist[:, 3:] = continuous_quats(wrist[:, 3:])
        fingers = fingers.copy()
        if squeeze is not None and side in squeeze:
            fingers = fingers + squeeze[side]
        pos, quat, fing = resample(times, ref_t, wrist, fingers)
        pos_s = smooth(pos, smooth_k)
        vel = np.gradient(pos_s, control_dt, axis=0)
        acc = np.gradient(smooth(vel, smooth_k), control_dt, axis=0)
        # world angular velocity from quaternion differences
        omega = np.zeros_like(pos)
        for t in range(len(quat) - 1):
            omega[t] = quat_log(quat_mul(quat[t + 1], quat_conj(quat[t]))) / control_dt
        omega[-1] = omega[-2]
        omega = smooth(omega, smooth_k)
        alpha = np.gradient(omega, control_dt, axis=0)
        # feed-forward ramps in over the first 0.5 s so the initial pose equals the IK pose
        ramp = np.clip(times / 0.5, 0.0, 1.0)[:, None]
        vel, acc, omega, alpha = vel * ramp, acc * ramp, omega * ramp, alpha * ramp
        mass, inertia = hand_mass_inertia(model, side)
        sv = servos[f"{side}_wrist_joint"]
        tpos = pos + ff_gain * (mass * acc + sv["kd_translation"] * vel) / sv["kp_translation"]
        rot = ff_gain * (inertia * alpha + sv["kd_rotation"] * omega) / sv["kp_rotation"]
        tquat = np.stack([quat_mul(axis_angle_quat(r), q) for r, q in zip(rot, quat)])
        tquat /= np.linalg.norm(tquat, axis=1, keepdims=True)
        plan[side] = (np.concatenate([tpos, tquat], 1), fing)
    return times, plan
