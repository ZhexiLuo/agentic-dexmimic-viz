import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R

ORDER = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]


def rotation(q):
    return R.from_quat(q, scalar_first=True)


def quat(r):
    return r.as_quat(scalar_first=True)


class Hand:
    def __init__(self, model: mj.MjModel, k: int) -> None:
        self.m = model
        self.s = mj.MjData(model)
        self.k = k
        self.s.qpos[:7] = [0, 0, 1, 1, 0, 0, 0]
        self.s.qpos[7 + 29 * (1 - k) : 10 + 29 * (1 - k)] = [2, 2, 2]
        self.pos = slice(7 + 29 * k, 36 + 29 * k)
        self.vel = slice(6 + 28 * k, 34 + 28 * k)
        self.ids = (
            np.array(
                [3, 5, 7, 8, 10, 12, 13, 14, 16, 18, 19, 20, 22, 24, 25, 26, 28, 31, 32, 33, 35]
            )
            + 34 * k
        )
        self.lo, self.hi = model.actuator_ctrlrange[22 * k : 22 * k + 22].T
        self.rest = np.array(
            [1.15, 0, 0.3, 0, 0.4] + [0.55, 0, 0.85, 0.45] * 3 + [0.1, 0.55, 0, 0.85, 0.45]
        )
        self.jac = np.empty((21, 3, model.nv))

    def points(self, x: np.ndarray) -> np.ndarray:
        self.s.qpos[self.pos] = x
        self.s.qpos[self.pos.start + 2] += 1
        mj.mj_kinematics(self.m, self.s)
        return self.s.xpos[self.ids] - [0, 0, 1]

    def preload(self, pose: np.ndarray, forces: np.ndarray) -> np.ndarray:
        self.points(pose)
        mj.mj_comPos(self.m, self.s)
        for b, a in zip(self.ids[4:17:4], self.jac):
            mj.mj_jacBody(self.m, self.s, a, None, b)
        tau = np.einsum("ij,ijk->k", forces, self.jac[:4, :, self.vel][:, :, 6:])
        return tau / self.m.actuator_gainprm[22 * self.k : 22 * self.k + 22, 0]

    def fit(self, target: np.ndarray, x=None, w=None, iterations: int = 25) -> np.ndarray:
        if x is None:
            init = self.points(np.r_[np.zeros(3), 1.0, 0.0, 0.0, 0.0, self.rest])
            r = R.align_vectors(target - target.mean(0), init - init.mean(0))[0]
            x = np.r_[target.mean(0) - r.apply(init.mean(0)), quat(r), self.rest]
        if w is None:
            w = np.ones(21)
            w[4::4] = 6
        w2 = np.repeat(w * w, 3)
        for j in range(iterations):
            diff = (target - self.points(x)).ravel()
            mj.mj_comPos(self.m, self.s)
            for b, a in zip(self.ids, self.jac):
                mj.mj_jacBody(self.m, self.s, a, None, b)
            A = self.jac[:, :, self.vel].reshape(63, 28)
            H = A.T * w2 @ A + np.eye(28) * (0.0004 if j < 5 else 0.00008)
            rhs = A.T @ (w2 * diff)
            H[6:, 6:] += np.eye(22) * 0.000045
            rhs[6:] += 0.000045 * (self.rest - x[7:])
            delta = np.linalg.solve(H, rhs)
            # Fix saturated finger joints and resolve for the remaining degrees of freedom.
            for _ in range(5):
                clipped = (x[7:] + delta[6:]).clip(self.lo, self.hi) - x[7:]
                idx = np.flatnonzero(abs(delta[6:] - clipped) > 1e-7) + 6
                if len(idx) == 0:
                    break
                rhs -= H[:, idx] @ clipped[idx - 6]
                H[:, idx] = 0
                H[idx, :] = 0
                H[idx, idx] = 1
                rhs[idx] = clipped[idx - 6]
                delta = np.linalg.solve(H, rhs)
            delta *= min(1, 0.45 / np.max(abs(delta)))
            x = np.r_[
                x[:3] + delta[:3],
                quat(rotation(x[3:7]) * R.from_rotvec(delta[3:6])),
                (x[7:] + delta[6:]).clip(self.lo, self.hi),
            ]
        return x
