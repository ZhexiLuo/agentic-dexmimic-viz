"""Closed-loop retargeting policy: IK reference + pose-servo feed-forward/integral wrist control + finger targets.

Works on plain arrays so the same code runs in the local MuJoCo replica (sim_local.py) and in the benchmark client.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R


def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_log(q):  # wxyz -> rotation vector
    return R.from_quat([q[1], q[2], q[3], q[0]]).as_rotvec()


def quat_exp(v):
    x, y, z, w = R.from_rotvec(v).as_quat()
    return np.array([w, x, y, z])


class Reference:
    """Time-interpolated per-hand IK reference with finite-difference velocity/acceleration."""

    def __init__(self, ik, hz=30.0):
        self.hz = hz
        self.ik = ik
        self.n = len(next(iter(ik.values()))["pos"])
        self.vel, self.acc, self.omega = {}, {}, {}
        for side, o in ik.items():
            P = o["pos"]
            v = np.gradient(P, 1 / hz, axis=0)
            a = np.gradient(v, 1 / hz, axis=0)
            # smooth acc a little (central differences of 30 Hz data are noisy)
            k = np.array([1, 2, 3, 2, 1], float); k /= k.sum()
            a = np.stack([np.convolve(np.pad(a[:, i], 2, mode="edge"), k, "valid") for i in range(3)], 1)
            Rs = R.from_quat(o["quat"][:, [1, 2, 3, 0]])
            om = np.zeros_like(P)
            for f in range(self.n - 1):  # body-frame angular velocity
                om[f] = (Rs[f].inv() * Rs[f + 1]).as_rotvec() * hz
            om[-1] = om[-2]
            om[1:-1] = 0.5 * (om[:-2] + om[1:-1])
            self.vel[side], self.acc[side], self.omega[side] = v, a, om

    def sample(self, side, t):
        f = np.clip(t * self.hz, 0, self.n - 1)
        i = int(min(np.floor(f), self.n - 2)); u = f - i
        o = self.ik[side]
        p = (1 - u) * o["pos"][i] + u * o["pos"][i + 1]
        q0, q1 = o["quat"][i], o["quat"][i + 1]
        dq = quat_log(qmul(q0 * [1, -1, -1, -1], q1))
        q = qmul(q0, quat_exp(u * dq))
        fing = (1 - u) * o["fingers"][i] + u * o["fingers"][i + 1]
        v = (1 - u) * self.vel[side][i] + u * self.vel[side][i + 1]
        a = (1 - u) * self.acc[side][i] + u * self.acc[side][i + 1]
        w = (1 - u) * self.omega[side][i] + u * self.omega[side][i + 1]
        return p, q, fing, v, a, w


class WristController:
    """Inverts F = kp (p* - p) - kd v for the reference motion and adds a clipped integral on observed error."""

    def __init__(self, servo, mass, params):
        self.s = servo; self.m = mass; self.p = params
        self.ip = np.zeros(3); self.ir = np.zeros(3)

    def target(self, p_ref, q_ref, v_ref, a_ref, w_ref, p_obs, q_obs, dt):
        s, P = self.s, self.p
        ep = p_ref - p_obs
        self.ip = np.clip(self.ip + P["ki_t"] * ep * dt, -P["imax_t"], P["imax_t"])
        p_t = p_ref + (s["kd_translation"] * v_ref + self.m * a_ref) / s["kp_translation"] + self.ip
        # rotation: error in body frame
        er = quat_log(qmul(q_obs * [1, -1, -1, -1], q_ref)) if q_obs is not None else np.zeros(3)
        self.ir = np.clip(self.ir + P["ki_r"] * er * dt, -P["imax_r"], P["imax_r"])
        corr = (s["kd_rotation"] * w_ref) / s["kp_rotation"] + self.ir
        q_t = qmul(q_ref, quat_exp(corr))
        return p_t, q_t / np.linalg.norm(q_t)


DEFAULT_PARAMS = {"ki_t": 8.0, "imax_t": 0.1, "ki_r": 4.0, "imax_r": 0.3, "lead_s": 0.01}
