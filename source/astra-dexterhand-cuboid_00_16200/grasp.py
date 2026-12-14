"""Contact IK for the left Sharpa hand on the rectangular bar."""

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

BODIES = [3, 5, 7, 8, 10, 12, 13, 14, 16, 18, 19, 20, 22, 24, 25, 26, 28, 31, 32, 33, 35]
MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
PADS = [15, 25, 35, 45, 57]


def quat(r: Rotation) -> np.ndarray:
    return r.as_quat(scalar_first=True)


def rotation(q: np.ndarray) -> Rotation:
    return Rotation.from_quat(q, scalar_first=True)


def solve(task):
    m = mj.MjModel.from_xml_path(str(task.scene_xml))
    d = mj.MjData(m)
    d.qpos[36:39] = [0.65, 0, 1.25]
    p, q = task.demo.part_pose("cuboid")
    ref = (task.demo.hands["left"].joints_m[0, MANO] - p[0]) @ rotation(q[0]).as_matrix()
    d.qpos[:7] = [0, 0, 1.2, 1, 0, 0, 0]
    center = 0.005
    importance = 180
    base = Rotation.from_rotvec([-0.55, 0, 0]) * Rotation.from_matrix(
        [[0, -1, 0], [0, 0, -1], [1, 0, 0]]
    )
    thumb = [1.44, -0.04, 0.55, -0.1, 0.6]
    flex = [0.93, 0, 1.38, 0.96]
    start = np.r_[
        np.array([center, 0, 0]) + base.apply([-0.048, 0, -0.09]),
        [0] * 3,
        thumb,
        flex,
        flex,
        flex,
        0.1,
        flex,
    ]
    geoms = np.where(m.geom_contype[5:58])[0] + 5
    touch = np.searchsorted(geoms, PADS)
    goals = np.array(
        [
            [-0.003, 0, -0.029],
            [0.027, -0.03, -0.005],
            [0.027, -0.01, -0.005],
            [0.027, 0.01, -0.005],
            [0.027, 0.03, -0.005],
        ]
    )
    lo, hi = m.actuator_ctrlrange[:22].T

    # Use the contact pad centers to choose faces, and mesh distances to refine contact.
    def cost(x):
        d.qpos[7:10] = x[:3] + d.qpos[:3]
        d.qpos[10:14] = quat(Rotation.from_rotvec(x[3:6]) * base)
        d.qpos[14:36] = x[6:]
        mj.mj_fwdPosition(m, d)
        pts = d.xpos[BODIES] - d.qpos[:3]
        pads = (d.geom_xpos[PADS] - d.qpos[:3] - [center, 0, 0]) @ base.as_matrix()
        gaps = np.array([mj.mj_geomDistance(m, d, 3, i, 0.05, None) for i in geoms])
        selfpen = np.linalg.norm([min(c.dist, 0) for c in d.contact if min(c.geom) >= 5])
        first_tip = np.linalg.norm(pts[4::4] - ref[4::4], axis=-1).mean()
        first_kp = np.linalg.norm(pts - ref, axis=-1).mean()
        return np.r_[
            max(first_tip - 0.026, 0) * 3000,
            max(first_kp - 0.036, 0) * 3000,
            ((pads - goals) * [800, 280, 650]).ravel(),
            (pts - ref).ravel() * importance,
            (x - start)[6:] * 5,
            x[3:6] * 12,
            scale * np.minimum(gaps + 0.0006, 0),
            scale * (gaps[touch] + 0.0005) * 0.6,
            selfpen * 3000,
            (x[:3] - start[:3]) * 210,
        ]

    x = start
    for scale in [240, 1800, 7000]:
        x = least_squares(
            cost,
            x,
            bounds=(np.r_[[-np.inf] * 6, lo], np.r_[[np.inf] * 6, hi]),
            max_nfev=24,
            ftol=1e-5,
        ).x
    u = np.array([0.03, 0, 0.06, 0, 0.17] + [0.07, 0, 0.15, 0.11] * 3 + [0.02, 0.07, 0, 0.15, 0.11])
    return x[:3], Rotation.from_rotvec(x[3:6]) * base, x[6:], u / 10
