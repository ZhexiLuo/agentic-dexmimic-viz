"""Closed-form feedforward controller that replays the IK plan through the bench's pose and finger servos."""

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R, Slerp


def _smooth(x, k=2):
    if k <= 0:
        return x
    w = np.exp(-0.5 * (np.arange(-2 * k, 2 * k + 1) / k) ** 2)
    w /= w.sum()
    pad = np.concatenate([np.repeat(x[:1], 2 * k, 0), x, np.repeat(x[-1:], 2 * k, 0)])
    return np.stack([np.convolve(pad[:, i], w, mode="valid") for i in range(x.shape[1])], 1)


class Trajectory:
    """Plan at 30 Hz, upsampled; gives wrist pose/vel/acc and finger targets at any time."""

    def __init__(self, time_s, wrist, fingers, dt=1 / 300.0, smooth_k=1):
        self.t0, self.t1 = float(time_s[0]), float(time_s[-1])
        self.dt = dt
        n = int(round((self.t1 - self.t0) / dt)) + 1
        t = np.clip(self.t0 + dt * np.arange(n), self.t0, self.t1)
        self.t = t
        pos = np.stack([np.interp(t, time_s, wrist[:, i]) for i in range(3)], 1)
        q = wrist[:, 3:].copy()
        for i in range(1, len(q)):
            if q[i] @ q[i - 1] < 0:
                q[i] = -q[i]
        rot = Slerp(time_s, R.from_quat(q, scalar_first=True))(t)
        # smooth position at 30 Hz before differentiating
        pos30 = _smooth(wrist[:, :3], smooth_k)
        pos_s = np.stack([np.interp(t, time_s, pos30[:, i]) for i in range(3)], 1)
        rv30 = R.from_quat(q, scalar_first=True)
        self.pos = pos
        self.rot = rot
        # velocities and accelerations at 30 Hz with central differences, then interpolated
        h = float(time_s[1] - time_s[0])
        v30 = np.gradient(pos30, h, axis=0)
        a30 = np.gradient(_smooth(v30, smooth_k), h, axis=0)
        # angular velocity in the body frame at 30 Hz
        rel = (rv30[:-1].inv() * rv30[1:]).as_rotvec() / h
        w30 = np.vstack([rel[:1], 0.5 * (rel[1:] + rel[:-1]), rel[-1:]])
        w30 = _smooth(w30, smooth_k)
        al30 = np.gradient(w30, h, axis=0)
        ip = lambda arr: np.stack([np.interp(t, time_s, arr[:, i]) for i in range(arr.shape[1])], 1)
        self.vel, self.acc, self.omega, self.alpha = ip(v30), ip(a30), ip(w30), ip(al30)
        self.fingers = ip(fingers)

    def index(self, time):
        return int(np.clip(round((time - self.t0) / self.dt), 0, len(self.t) - 1))


def hand_inertia(model, side_wrist_joint, carriage_body):
    """Translational mass and body-frame rotational inertia (3x3) of a free-wrist hand at the model's default pose."""
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    M = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, d, M)
    v = int(model.joint(side_wrist_joint).dofadr[0])
    return float(model.body_subtreemass[model.body(carriage_body).id]), M[v + 3:v + 6, v + 3:v + 6].copy(), \
        M[v:v + 3, v:v + 3].copy()
