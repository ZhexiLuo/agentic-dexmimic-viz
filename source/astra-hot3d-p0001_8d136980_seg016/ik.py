from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R

# Map the demonstration and the two identical robot chains to wrist then thumb-to-pinky order.
MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
BODIES = np.array([3, 5, 7, 8, 10, 12, 13, 14, 16, 18, 19, 20, 22, 24, 25, 26, 28, 31, 32, 33, 35])
TIPS = np.arange(4, 21, 4)
SIDES = ["left", "right"]


def rot(q: np.ndarray) -> R:
    return R.from_quat(np.roll(q, -1, axis=-1))


def quat(r: R) -> np.ndarray:
    return np.roll(r.as_quat(), 1, axis=-1)


def fit(a: np.ndarray, b: np.ndarray) -> R:
    return R.align_vectors(b - b.mean(0), a - a.mean(0))[0]


class Scene:
    def __init__(self, task: Path):
        demo = h2r_io.load_task(task).demo
        self.p, q = demo.part_pose("target")
        self.r = rot(q)
        self.h = np.stack([demo.hands[s].joints_m[:, MANO] for s in SIDES])
        self.local = (self.h - self.p[:, None]) @ self.r.as_matrix()
        self.m = mj.MjModel.from_xml_path(str(task / "scene.xml"))
        self.d = mj.MjData(self.m)
        self.lo, self.hi = self.m.actuator_ctrlrange[:22].T
        self.jac = np.zeros((3, self.m.nv))

    def fk(self, s: int, x: np.ndarray) -> np.ndarray:
        q = self.d.qpos[7:].reshape(2, 29)[s]
        q[:3], q[3:7], q[7:] = x[:3], quat(R.from_rotvec(x[3:6])), x[6:]
        mj.mj_kinematics(self.m, self.d)
        mj.mj_comPos(self.m, self.d)
        return self.d.xpos[BODIES + 34 * s]

    def derivative(self, s: int, body: int, pos: np.ndarray) -> np.ndarray:
        mj.mj_jac(self.m, self.d, self.jac, None, pos, body)
        return self.jac[:, 6 + 28 * s : 34 + 28 * s].copy()

    def initialize(self, s: int, goal: np.ndarray) -> np.ndarray:
        x = np.zeros(28)
        x[6:] = [1, 0, 0.35, 0, 0.35] + [0.35, 0, 0.6, 0.3] * 3 + [0.1, 0.35, 0, 0.6, 0.3]
        palm = [0, 5, 9, 13, 17]
        a = self.fk(s, x)
        r = fit(a[palm], goal[palm])
        x[3:6] = r.as_rotvec()
        x[:3] = (goal - r.apply(a))[palm].mean(0)
        return x

    def solve(self, s: int, goal: np.ndarray, weights: np.ndarray, steps: int = 35) -> np.ndarray:
        start = self.initialize(s, goal)
        x = start.copy()
        for _ in range(steps):
            a = self.fk(s, x)
            jac = np.vstack([self.derivative(s, b, v) for b, v in zip(BODIES + 34 * s, a)])
            w = weights.repeat(3)
            mat = jac * w[:, None]
            rhs = (goal - a).ravel() * w
            reg = np.r_[np.zeros(6), np.full(22, 0.006**2)]
            delta = np.linalg.solve(
                mat.T @ mat + np.diag(reg + 0.009**2), mat.T @ rhs + reg * (start - x)
            )
            delta *= 0.7 / max(1.0, np.abs(delta[3:]).max() / 0.45)
            x[:3] += delta[:3]
            x[3:6] = (R.from_rotvec(x[3:6]) * R.from_rotvec(delta[3:6])).as_rotvec()
            x[6:] = np.clip(x[6:] + delta[6:], self.lo, self.hi)
        return x
