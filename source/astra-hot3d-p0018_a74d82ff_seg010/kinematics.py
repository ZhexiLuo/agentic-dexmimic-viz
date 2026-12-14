import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

ORDER = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
TIPS = np.arange(4, 21, 4)
FINGERS = ["thumb", "index", "middle", "ring", "pinky"]


def matrix(q):
    return Rotation.from_quat(q[..., [1, 2, 3, 0]]).as_matrix()


def quat(r):
    return Rotation.from_matrix(r).as_quat()[..., [3, 0, 1, 2]]


def transform(x, r, q):
    q = np.broadcast_to(q, x.shape[:-1] + (29,))
    return np.concatenate(
        [x + (r @ q[..., :3, None])[..., 0], quat(r @ matrix(q[..., 3:7])), q[..., 7:]],
        axis=-1,
    )


class Hand:
    def __init__(self, model, side):
        self.m = model
        self.d = mj.MjData(model)
        self.side = side
        start = model.joint(side + "_wrist_joint")
        self.s = slice(start.qposadr[0], start.qposadr[0] + 29)
        self.v = slice(start.dofadr[0], start.dofadr[0] + 28)
        self.lo, self.hi = model.jnt_range[start.id + 1 : start.id + 23].T
        names = ["hand_C_MC"]
        for f in FINGERS:
            parts = ["MC", "PP", "DP"] if f == "thumb" else ["PP", "MP", "DP"]
            names.extend(f + "_" + part for part in parts + ["fingertip"])
        self.ids = np.array([model.body(side + "_" + name).id for name in names])
        self.jac = np.empty((3, model.nv))
        self.delta = np.zeros(model.nv)
        self.d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
        self.d.qpos[[7, 36]] = 2

    def fk(self, q):
        self.d.qpos[self.s] = q
        mj.mj_kinematics(self.m, self.d)
        mj.mj_comPos(self.m, self.d)
        return self.d.xpos[self.ids]

    def derivative(self, body, point):
        mj.mj_jac(self.m, self.d, self.jac, None, point, body)
        return self.jac[:, self.v].copy()

    def advance(self, q, delta):
        self.delta[self.v] = delta
        self.d.qpos[self.s] = q
        mj.mj_integratePos(self.m, self.d.qpos, self.delta, 1.0)
        result = self.d.qpos[self.s].copy()
        result[7:] = np.clip(result[7:], self.lo, self.hi)
        return result

    def initial(self, goal):
        q = np.array(
            [0.0, 0, 0, 1, 0, 0, 0, 1.1, 0, 0.45, 0, 0.45]
            + [0.55, 0, 0.7, 0.4] * 3
            + [0.12, 0.55, 0, 0.7, 0.4]
        )
        subset = [0, 5, 9, 13, 17, 8, 12, 16]
        points = self.fk(q)[subset]
        target = goal[subset]
        u, _, vt = np.linalg.svd(
            (target - target.mean(0)).T @ (points - points.mean(0))
        )
        r = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
        return transform(target.mean(0) - r @ points.mean(0), r, q)

    def ik(self, goal, prior=None, steps=12):
        q = self.initial(goal) if prior is None else prior.copy()
        weights = np.ones((21, 1))
        weights[TIPS] = 2.3
        damping = np.diag([0.002] * 3 + [0.00045] * 3 + [0.00016] * 22)
        for _ in range(steps):
            points = self.fk(q)
            jac = np.stack([self.derivative(b, p) for b, p in zip(self.ids, points)])
            a = (weights[:, :, None] * jac).reshape(-1, 28)
            diff = (weights * (goal - points)).ravel()
            rhs = a.T @ diff
            if prior is not None:
                rhs[6:] += 0.00004 * (prior[7:] - q[7:])
            delta = np.linalg.solve(a.T @ a + damping, rhs)
            q = self.advance(q, delta)
        return q
