"""Bimanual grasp and free motion inverse kinematics."""

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
TIPS = [4, 8, 12, 16, 20]
SIDES = ["left", "right"]


def smooth(a, sigma):
    return gaussian_filter1d(a, sigma, axis=0, mode="nearest")


def rot(q):
    return Rotation.from_quat(q, scalar_first=True)


def quat(r):
    return r.as_quat(scalar_first=True)


def keypoints(m, side):
    names = ["hand_C_MC", "thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"]
    for finger in ["index", "middle", "ring", "pinky"]:
        names.extend(f"{finger}_{link}" for link in ["PP", "MP", "DP", "fingertip"])
    return [m.body(f"{side}_{name}").id for name in names]


class Hand:
    def __init__(self, task, m, i):
        self.m = m
        self.d = mj.MjData(m)
        self.i = i
        self.j = 7 + 29 * i
        self.v = 6 + 28 * i
        self.bodies = keypoints(m, SIDES[i])
        self.ref = task.demo.hands[SIDES[i]].joints_m[:, MANO]
        self.limits = m.actuator_ctrlrange[22 * i : 22 * i + 22].T
        self.sign = 2 * i - 1
        self.q = self.d.qpos[self.j : self.j + 29]
        self.jac = np.empty((21, 3, m.nv))

    def initialize(self, target):
        self.q[:7] = [0, 0, 0, 1, 0, 0, 0]
        self.q[7:] = [0.8, 0, 0.4, 0, 0.3] + [0.4, 0, 0.7, 0.4] * 3 + [0.1, 0.4, 0, 0.7, 0.4]
        mj.mj_kinematics(self.m, self.d)
        model = self.d.xpos[self.bodies]
        r, _ = Rotation.align_vectors(target - target.mean(0), model - model.mean(0))
        self.q[3:7] = quat(r)
        self.q[:3] = target.mean(0) - r.apply(model.mean(0))

    def solve(self, target: np.ndarray, weights: np.ndarray, n: int) -> np.ndarray:
        """Warm-start a damped Jacobian solve and pin joints at active limits."""
        m, d, q = self.m, self.d, self.q
        v = slice(self.v, self.v + 28)
        step = np.zeros(m.nv)
        for _ in range(n):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            p = d.xpos[self.bodies]
            for k, b in enumerate(self.bodies):
                mj.mj_jac(m, d, self.jac[k], None, p[k], b)
            a = (self.jac[:, :, v] * weights[:, :, None]).reshape(-1, 28)
            y = ((target - p) * weights).ravel()
            mat = a.T @ a + np.diag([0.15] * 3 + [0.003] * 3 + [0.00025] * 22)
            rhs = a.T @ y
            delta = np.linalg.solve(mat, rhs)
            for _ in range(4):
                fixed = np.where(
                    (q[7:] + delta[6:] < self.limits[0]) | (q[7:] + delta[6:] > self.limits[1])
                )[0]
                if not len(fixed):
                    break
                mat[fixed + 6] = np.eye(28)[fixed + 6]
                rhs[fixed + 6] = np.clip(q[7:] + delta[6:], *self.limits)[fixed] - q[7 + fixed]
                delta = np.linalg.solve(mat, rhs)
            step[v] = delta / max(1, np.max(abs(delta)) / 0.25)
            mj.mj_integratePos(m, d.qpos, step, 1.0)
            q[7:] = np.clip(q[7:], *self.limits)
        return q.copy()

    def grasp(self, local: np.ndarray) -> np.ndarray:
        """Align the three distal pads with the short edge in object coordinates."""
        target = local.copy()
        target[[8, 12, 16]] = (
            np.array([[222 * self.sign, -9, -36], [222 * self.sign, -7, -13], [222 * self.sign, -6, 11]])
            * 0.001
        )
        target[20, 2] = 0.036
        weights = np.ones((21, 3))
        weights[TIPS] = 2.0
        weights[[8, 12, 16]] = [15, 12, 5]
        self.initialize(target)
        self.solve(target, weights, 30)
        # Measure actual pad gaps against the two convex hulls along the rim.
        self.d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
        for _ in range(6):
            mj.mj_forward(self.m, self.d)
            for tip, gid in zip([8, 12, 16], [27, 37, 47]):
                gap = min(
                    mj.mj_geomDistance(self.m, self.d, gid + 54 * self.i, j, 0.05, None) for j in [3, 5]
                )
                target[tip, 0] -= self.sign * gap
            self.solve(target, weights, 5)
        return self.q.copy()
