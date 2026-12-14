from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
BODIES = [3, 5, 7, 8, 10, 12, 13, 14, 16, 18, 19, 20, 22, 24, 25, 26, 28, 31, 32, 33, 35]


def rotation(q: np.ndarray) -> Rotation:
    return Rotation.from_quat(np.roll(q, -1, axis=-1))


def quat(r: Rotation) -> np.ndarray:
    return np.roll(r.as_quat(), 1, axis=-1)


class Reference:
    def __init__(self, task_dir: Path):
        task = h2r_io.load_task(task_dir)
        self.model = mj.MjModel.from_xml_path(str(task.scene_xml))
        self.p, q = task.demo.part_pose("ring")
        self.r = rotation(q)
        self.hand = task.demo.hands["left"].joints_m[:, MANO]
        self.local = np.einsum("tji,tkj->tki", self.r.as_matrix(), self.hand - self.p[:, None])
        wrist = self.local[:, 0]
        # Factor the axial rotation out before fitting a common grasp.
        self.spin = np.unwrap(np.arctan2(-wrist[:, 2], wrist[:, 0]))
        self.basis = self.r * Rotation.from_rotvec(self.spin[:, None] * np.array([0, 1, 0]))
        self.aligned = np.einsum("tji,tkj->tki", self.basis.as_matrix(), self.hand - self.p[:, None])


def solve(ref: Reference) -> tuple[np.ndarray, np.ndarray]:

    m = ref.model
    d = mj.MjData(m)
    d.qpos[:7] = [0, 0, 1.3, 1, 0, 0, 0]
    d.qpos[36:39] = [0, 0, 1]
    frame = Rotation.from_matrix([[-0.59, -0.16, -0.8], [0.78, -0.36, -0.5], [-0.22, -0.92, 0.33]])
    init = np.r_[
        0.138,
        0.024,
        0.012,
        frame.as_rotvec(),
        1.0,
        -0.08,
        0.6,
        0.0,
        0.65,
        0.48,
        0,
        1,
        0.65,
        0.69,
        0.03,
        1.6,
        0.7,
        0.72,
        0.03,
        1.5,
        0.7,
        0.05,
        0.78,
        0.05,
        1.45,
        0.65,
    ]
    # Local distances below are in millimeters. The first two contacts oppose across the rim.
    goal = ref.aligned[80:340].mean(0)
    tips = np.array([[-4, 23, 42], [-9, -20, 42], [12, 2, 18], [17, 2, -2], [6, 1, -23]])
    weights = np.ones((21, 1))
    weights[4::4] = 1.8
    bounds = np.vstack([np.tile([-4.0, 4.0], (6, 1)), m.actuator_ctrlrange[:22]])

    def residual(x):
        d.qpos[7:10] = x[:3] + d.qpos[:3]
        d.qpos[10:14] = quat(Rotation.from_rotvec(x[3:6]))
        d.qpos[14:36] = x[6:]
        mj.mj_fwdPosition(m, d)
        pts = (d.xpos[BODIES] - d.qpos[:3]) * 1000
        pen = np.zeros(m.ngeom)
        for c in d.contact:
            g, h = sorted(c.geom)
            pen[h] = min(pen[h], c.dist * 1000 + (0.45 if g < 27 else 0.1))
        return np.concatenate(
            [
                ((pts - goal * 1000) * weights).ravel(),
                ((pts[4::4] - tips) * np.array([9, 9, 4, 4, 4])[:, None]).ravel(),
                (x[3:] - init[3:]) * 6,
                pen * collision_weight,
            ]
        )

    x = init
    for collision_weight in (0, 5, 30, 90):
        x = least_squares(residual, x, bounds=bounds.T, max_nfev=55).x
    residual(x)
    return np.r_[x[:3], d.qpos[10:36]], d.xpos[BODIES] - d.qpos[:3]


def extension(ref: Reference, g: np.ndarray, phase: float) -> np.ndarray:
    m = ref.model
    d = mj.MjData(m)
    d.qpos[:7] = [0, 0, 1.4, 1, 0, 0, 0]
    d.qpos[7:36] = g
    d.qpos[9] += 1.4
    d.qpos[36:39] = [0, 0, 2]
    goal = Rotation.from_rotvec([0, -phase, 0]).apply(ref.aligned[0])

    def fun(x):
        d.qpos[23:36] = x
        mj.mj_fwdPosition(m, d)
        diff = d.xpos[BODIES] - d.qpos[:3] - goal
        pen = np.zeros(m.ngeom)
        for c in d.contact:
            h = max(c.geom)
            pen[h] = min(pen[h], c.dist + 0.0005)
        return np.r_[diff[9:].ravel(), diff[12::4].ravel() * 4, (x - g[16:]) * 0.008, pen * w]

    x = g[16:]
    for w in (2, 10, 60):
        x = least_squares(fun, x, bounds=m.actuator_ctrlrange[9:22].T, max_nfev=45).x
    return np.r_[g[:16], x]
