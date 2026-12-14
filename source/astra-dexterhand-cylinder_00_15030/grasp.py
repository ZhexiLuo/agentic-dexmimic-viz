"""Compute a left-hand grasp with mesh distance and kinematic constraints."""

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

BODIES = [3, 5, 7, 8, 10, 12, 13, 14, 16, 18, 19, 20, 22, 24, 25, 26, 28, 31, 32, 33, 35]
MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]


def rotation(q: np.ndarray) -> Rotation:
    return Rotation.from_quat(q, scalar_first=True)


def grasp(task) -> np.ndarray:
    depth = 0.00035
    model = mj.MjModel.from_xml_path(str(task.scene_xml))
    data = mj.MjData(model)
    human = task.demo.hands["left"].joints_m[0, MANO]
    center, quat = task.demo.part_pose("cylinder")
    data.qpos[:7] = np.r_[center[0], quat[0]]
    data.qpos[36:39] = [0.55, 0.3, 1.2]
    axis = rotation(quat[0]).as_matrix()[:, 1]
    forward = np.cross([0.0, 0.0, 1.0], axis)
    forward /= np.linalg.norm(forward)
    basis = Rotation.from_matrix(np.column_stack([np.cross(axis, forward), axis, forward]))
    base = basis * Rotation.from_rotvec([0, -0.2, 0])
    fingers = [1.47, 0.08, 0.65, 0, 0.6] + [0.2, 0.0, 1.25, 0.95] * 3 + [0.1, 0.25, 0, 1.25, 0.95]
    origin = center[0] + axis * 0.006 - base.apply([0.048, 0.0, 0.105])
    # Bring each observed hand into the initial cylinder frame.
    local = rotation(quat[0]) * rotation(quat).inv()
    mean_hand = np.einsum(
        "nij,nkj->ki", local.as_matrix(), task.demo.hands["left"].joints_m[:, MANO] - center[:, None]
    ) / len(center)
    human = human * 0.5 + 0.5 * (center[0] + mean_hand)
    initial = np.r_[origin, np.zeros(3), fingers]
    bounds = np.vstack([np.tile([-np.inf, np.inf], (6, 1)), model.actuator_ctrlrange[:22]])
    geoms = np.flatnonzero((model.geom_group == 3) & (model.geom_bodyid >= 3) & (model.geom_bodyid <= 35))
    contacts = [13, 21, 31, 41, 53]
    weights = np.ones((21, 1))
    weights[4::4] = 2.2

    def residual(x: np.ndarray) -> np.ndarray:
        attitude = base * Rotation.from_rotvec(x[3:6])
        data.qpos[7:10] = x[:3]
        data.qpos[10:14] = attitude.as_quat(scalar_first=True)
        data.qpos[14:36] = x[6:]
        mj.mj_fwdPosition(model, data)
        gaps = np.zeros(58)
        for g in geoms:
            dist = mj.mj_geomDistance(model, data, 3, g, 0.04, None)
            gaps[g] = (dist + depth) if g in contacts else min(dist + depth, 0.0)
        collision = np.zeros(58)
        for c in data.contact:
            if min(c.geom) > 3:
                collision[c.geom1] = min(collision[c.geom1], c.dist + 0.0001)
        return np.r_[
            ((data.xpos[BODIES] - human) * weights).ravel(),
            0.009 * (x[6:] - fingers),
            0.036 * x[3:6],
            0.55 * (x[:3] - origin),
            penalty * gaps,
            penalty * collision,
        ]

    x = initial
    for penalty in [4.0, 32.0]:
        x = least_squares(residual, x, bounds=bounds.T, max_nfev=45, ftol=2e-6).x
    residual(x)
    return data.qpos[7:36].copy()
