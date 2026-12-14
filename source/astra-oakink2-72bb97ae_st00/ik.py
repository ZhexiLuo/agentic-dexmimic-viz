import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R

MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
TIPS = [4, 8, 12, 16, 20]


def rotation(q: np.ndarray) -> R:
    return R.from_quat(q, scalar_first=True)


def quat(r: R) -> np.ndarray:
    return r.as_quat(scalar_first=True)


class Hand:
    def __init__(self, task, model: mj.MjModel, side: str):
        self.model = model
        self.d = mj.MjData(model)
        self.d.qpos[[16, 45]] = 2
        self.ref = task.demo.hands[side].joints_m[:, MANO]
        wrist = model.joint(side + "_wrist_joint")
        start, dof = wrist.qposadr[0], wrist.dofadr[0]
        self.q = self.d.qpos[start : start + 29]
        self.cols = slice(dof, dof + 28)
        self.lo, self.hi = model.jnt_range[wrist.id + 1 : wrist.id + 23].T
        names = ["hand_C_MC", "thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"]
        names += [
            f"{digit}_{link}"
            for digit in ("index", "middle", "ring", "pinky")
            for link in ("PP", "MP", "DP", "fingertip")
        ]
        self.ids = [model.body(side + "_" + name).id for name in names]
        self.jac = np.empty((21, 3, model.nv))
        self.delta = np.zeros(model.nv)
        self.q[:] = np.r_[np.zeros(3), 1.0, 0.0, 0.0, 0.0, np.zeros(22)]
        self.neutral = self.points()

    def points(self) -> np.ndarray:
        mj.mj_kinematics(self.model, self.d)
        return self.d.xpos[self.ids]

    def align(self, target: np.ndarray) -> np.ndarray:
        idx = [1, 5, 9, 13, 17]
        r, _ = R.align_vectors(target[idx] - target[0], self.neutral[idx])
        return np.r_[
            target[0], quat(r), 1.0, 0.0, 0.4, 0.0, 0.3, [0.4, 0.0, 0.6, 0.3] * 3, 0.1, 0.4, 0.0, 0.6, 0.3
        ]

    def fit(
        self, target: np.ndarray, seed: np.ndarray, steps: int = 12, tips: float = 2.0, extra=None
    ) -> np.ndarray:
        self.q[:] = seed
        w = np.ones((21, 1))
        w[TIPS] = tips
        damping = np.r_[[0.16] * 3, [0.018] * 3, [0.012] * 22] ** 2
        for _ in range(steps):
            pos = self.points()
            mj.mj_comPos(self.model, self.d)
            for b, j in zip(self.ids, self.jac):
                mj.mj_jacBody(self.model, self.d, j, None, b)
            jac = self.jac[:, :, self.cols]
            a = (jac * w[:, :, None]).reshape(-1, 28)
            b = ((target - pos) * w).ravel()
            if extra is not None:
                a, b = extra(self, a, b)
            lhs = a.T @ a + np.diag(damping)
            rhs = a.T @ b
            dq = np.linalg.solve(lhs, rhs)
            # Resolve the remaining degrees of freedom after clamping saturated joints.
            for _ in range(3):
                limits = np.clip(self.q[7:] + dq[6:], self.lo, self.hi) - self.q[7:]
                fixed = np.flatnonzero(abs(dq[6:] - limits) > 1e-7)
                if len(fixed) == 0:
                    break
                lhs[6 + fixed] = np.eye(28)[6 + fixed]
                rhs[6 + fixed] = limits[fixed]
                dq = np.linalg.solve(lhs, rhs)
            self.delta[self.cols] = dq * min(1, 0.3 / np.max(abs(dq)))
            mj.mj_integratePos(self.model, self.d.qpos, self.delta, 1.0)
            self.q[7:] = np.clip(self.q[7:], self.lo, self.hi)
        return self.q.copy()
