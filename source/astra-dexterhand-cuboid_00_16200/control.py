import numpy as np
from fit import cloud, fit, targets
from grasp import quat, rotation
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R


def smooth(x, sd):
    return gaussian_filter1d(x, sd, axis=0, mode="nearest")


def path(task, grasp, rad=0.38, limit=0.038):
    p, q = task.demo.part_pose("cuboid")
    t, r, _, _ = fit(cloud(task, grasp), targets(task), rad, limit)
    ramp = np.minimum(np.arange(len(p)) / 7, 1)[:, None]
    pos = smooth(p, 1.45) + smooth(rotation(q).apply(t), 2.6) * ramp
    orient = R.from_rotvec(smooth(rotation(q).apply(r.as_rotvec()), 2.6) * ramp) * rotation(q)
    q = quat(orient)
    q[1:] *= np.cumprod(np.sign((q[1:] * q[:-1]).sum(1)))[:, None]
    orient = rotation(smooth(q, 1.7))
    return pos, orient


class Motion:
    def __init__(self, task, grasp, force=10):
        self.a, self.b, self.fingers, u = grasp
        self.squeeze = self.fingers + u * force
        p, q = task.demo.part_pose("cuboid")
        self.start = np.r_[
            p[0] + rotation(q[0]).apply(self.a), quat(rotation(q[0]) * self.b), self.fingers
        ]
        self.p, self.r = path(task, grasp)
        self.rv = self.r.as_matrix()
        self.v = np.gradient(self.p, axis=0) * 30
        self.omega = (self.r[1:] * self.r[:-1].inv()).as_rotvec() * 30
        self.omega = np.vstack(
            [self.omega[0], (self.omega[1:] + self.omega[:-1]) / 2, self.omega[-1]]
        )
        # Invert the nominal second-order wrist servos, with a vertical load offset.
        self.ff = self.p + 0.208 * self.v + 0.011 * np.gradient(self.v, axis=0) * 30 + [0, 0, 0.004]
        self.mat = (
            self.rv
            + 0.208 * np.gradient(self.rv, axis=0) * 30
            + 0.011 * np.gradient(np.gradient(self.rv, axis=0), axis=0) * 900
        )
        self.turn = (
            R.from_rotvec(0.204 * self.omega + 0.01025 * np.gradient(self.omega, axis=0) * 30)
            * self.r
        )
        self.states = {}

    def command(self, i, obj, wrist, key):
        a, b = self.states.get(key, (self.a, self.b))
        ro = rotation(obj[3:7])
        rw = rotation(wrist[3:7])
        # Filter the measured grasp separately for each physical world.
        alpha = 0.13
        a = a + alpha * (ro.inv().apply(np.subtract(wrist[:3], obj[:3])) - a)
        b = R.from_rotvec(alpha * (ro.inv() * rw * b.inv()).as_rotvec()) * b
        self.states[key] = (a, b)
        k = max(0, round(i - 0.5))
        dp = self.p[k] + self.rv[k] @ a - wrist[:3]
        dr = (self.r[k] * b * rw.inv()).as_rotvec()
        j = int(i)
        following = min(j + 1, len(self.p) - 1)
        w = i - j
        trans = (
            (1 - w) * (self.ff[j] + self.mat[j] @ a)
            + w * (self.ff[following] + self.mat[following] @ a)
            + 1.4 * dp
        )
        delta = (self.turn[following] * self.turn[j].inv()).as_rotvec()
        rot = R.from_rotvec(w * delta + 1.4 * dr) * self.turn[j] * b
        return trans, rot
