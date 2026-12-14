"""Fit the left Sharpa hand around the lower part of the target."""

import argparse
from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation


MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
BODIES = [4, 6, 8, 9, 11, 13, 14, 15, 17, 19, 20, 21, 23, 25, 26, 27, 29, 32, 33, 34, 36]
WEIGHTS = np.repeat([1] + [1, 1, 1, 2.5] * 5, 3)


def initial_pose(reference: np.ndarray) -> np.ndarray:
    forward = reference[9] - reference[0]
    across = reference[17] - reference[5]
    normal = np.cross(across, forward)
    across = np.cross(forward, normal)
    axes = np.column_stack([normal, across, forward])
    quat = Rotation.from_matrix(axes / np.linalg.norm(axes, axis=0)).as_quat()
    fingers = [1.1, 0, 0.4, 0, 0.4] + [0.55, 0, 0.6, 0.3] * 3 + [0, 0.65, 0, 0.8, 0.4]
    return np.r_[reference[0] + [0, 0, 0.09], np.roll(quat, 1), fingers]


def fit(model: mj.MjModel, data: mj.MjData, reference: np.ndarray, iterations: int) -> np.ndarray:
    prev = data.qpos[14:43].copy()
    jac = np.empty((3, model.nv))
    delta = np.zeros(model.nv)
    regularizer = np.diag(np.r_[[0.12] * 3, [0.015] * 3, [0.018] * 22])
    bound = np.r_[[0.008] * 3, [0.08] * 25]
    for _ in range(iterations):
        mj.mj_fwdPosition(model, data)
        residual = list(WEIGHTS * (reference - data.xpos[BODIES]).ravel())
        rows = []
        for body in BODIES:
            mj.mj_jacBody(model, data, jac, None, body)
            rows.extend(jac[:, 12:40].copy())
        rows = list(WEIGHTS[:, None] * np.array(rows))
        # Linearize clearance along the common normal at each near contact.
        for c in data.contact:
            a, b = model.geom_bodyid[c.geom]
            lo, hi = sorted([a, b])
            if not (3 <= hi < 37 or 3 <= lo < 37):
                continue
            gap = (0.007, 0.015, 0.010)[lo] if lo < 3 else (0.008 if hi >= 37 else 0.0015)
            if c.dist > gap:
                continue
            mj.mj_jac(model, data, jac, None, c.pos, b)
            row = c.frame[:3] @ jac[:, 12:40]
            mj.mj_jac(model, data, jac, None, c.pos, a)
            rows.append(10 * (row - c.frame[:3] @ jac[:, 12:40]))
            residual.append(10 * (gap - c.dist))
        q = data.qpos[21:43]
        lo, hi = model.jnt_range[3:25].T - q
        mat = np.vstack([rows, regularizer, regularizer])
        target = np.r_[residual, regularizer @ np.r_[np.zeros(6), prev[7:] - q], np.zeros(28)]
        limits = np.maximum(-bound, np.r_[-bound[:6], lo]), np.minimum(bound, np.r_[bound[:6], hi])
        delta[12:40] = lsq_linear(mat, target, bounds=limits, method="bvls").x
        mj.mj_integratePos(model, data.qpos, delta, 0.65)
    return data.qpos[14:43].copy()



