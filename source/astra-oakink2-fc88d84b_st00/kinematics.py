from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
TIPS = np.arange(4, 21, 4)


def rotation(q: np.ndarray) -> Rotation:
    return Rotation.from_quat(np.roll(q, -1, axis=-1))


def quaternion(r: Rotation) -> np.ndarray:
    return np.roll(r.as_quat(), 1, axis=-1)


def reference(task_path: Path):
    demo = h2r_io.load_task(task_path).demo
    hands = [demo.hands[s].joints_m[:, MANO] for s in ("left", "right")]
    p, q = demo.part_pose(demo.part_order[1])
    return *hands, p, rotation(q)


class Hand:
    def __init__(self, model: mj.MjModel, side: str):
        self.m = model
        self.d = mj.MjData(model)
        wrist = model.joint(side + "_wrist_joint")
        start = wrist.qposadr[0]
        self.v = wrist.dofadr[0]
        self.bodies = [model.body(side + "_wrist_carriage").id]
        for name in ("thumb", "index", "middle", "ring", "pinky"):
            links = ("MC", "PP", "DP") if name == "thumb" else ("PP", "MP", "DP")
            self.bodies.extend(
                model.body(f"{side}_{name}_{link}").id for link in (*links, "fingertip")
            )
        self.limits = model.jnt_range[wrist.id + 1 : wrist.id + 23].T
        self.q = self.d.qpos[start : start + 29]
        self.d.qpos[14:17] = [2, 0, 1]
        self.d.qpos[43:46] = [-2, 0, 1]

    def forward(self, q: np.ndarray) -> np.ndarray:
        self.q[:] = q
        mj.mj_fwdPosition(self.m, self.d)
        return self.d.xpos[self.bodies].copy()

    def jac(self, body: int, point: np.ndarray) -> np.ndarray:
        jp = np.empty((3, self.m.nv))
        mj.mj_jac(self.m, self.d, jp, None, point, body)
        return jp[:, self.v : self.v + 28]

    def pose(self, target: np.ndarray) -> np.ndarray:
        joints = (
            [1.1, 0, 0.45, 0, 0.5]
            + [0.65, 0, 1.0, 0.45] * 3
            + [0.1, 0.65, 0, 1.0, 0.45]
        )
        src = self.forward(np.r_[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, joints])
        x, y = src - src.mean(0), target - target.mean(0)
        r = Rotation.align_vectors(y, x)[0]
        return np.r_[
            target.mean(0) - r.apply(src.mean(0) - [0, 0, 1]), quaternion(r), joints
        ]

    def update(self, q: np.ndarray, dx: np.ndarray) -> np.ndarray:
        scale = min(1.0, 0.25 / (np.max(np.abs(dx[3:])) + 1e-12))
        r = rotation(q[3:7]) * Rotation.from_rotvec(scale * dx[3:6])
        return np.r_[
            q[:3] + scale * dx[:3],
            quaternion(r),
            np.clip(q[7:] + scale * dx[6:], *self.limits),
        ]

    def fit(
        self, target, q=None, steps=30, weights=None, constraints=None, prior=None
    ) -> np.ndarray:
        """Damped point IK with soft contacts and joint limits."""
        if q is None:
            q = self.pose(target)
        if weights is None:
            weights = np.ones(21)
            weights[TIPS] = 2.2
        for _ in range(steps):
            x = self.forward(q)
            a = np.vstack(
                [self.jac(i, p) * w for i, p, w in zip(self.bodies, x, weights)]
            )
            b = ((target - x) * weights[:, None]).ravel()
            if constraints:
                rows = constraints(self)
                if rows:
                    j, e = zip(*rows)
                    a = np.vstack((a, *j))
                    b = np.concatenate((b, e))
            norm = np.array([1.0] * 3 + [0.014] * 25)
            h = a.T @ a + np.diag(norm**2)
            g = a.T @ b
            if prior is not None:
                w, ref = prior
                h[6:, 6:] += np.diag(w**2)
                g[6:] += (ref[7:] - q[7:]) * w**2
            dx = np.linalg.solve(h, g)
            # Pin saturated increments and solve for the remaining degrees of freedom.
            for _ in range(4):
                low, high = self.limits - q[7:]
                clipped = np.clip(dx[6:], low, high)
                fixed = np.where(np.abs(clipped - dx[6:]) > 1e-9)[0]
                if not len(fixed):
                    break
                g[fixed + 6] = clipped[fixed]
                h[fixed + 6] = np.eye(28)[fixed + 6]
                dx = np.linalg.solve(h, g)
            q = self.update(q, dx)
        return q
