"""Compute bimanual whole-hand IK on the demonstration clock."""

import h2r_io
import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

ORDER = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
BODIES = np.array([4, 6, 8, 9, 11, 13, 14, 15, 17, 19, 20, 21, 23, 25, 26, 27, 29, 32, 33, 34, 36])


def rot(q: np.ndarray) -> R:
    return R.from_quat(q, scalar_first=True)


def quat(r: R) -> np.ndarray:
    return r.as_quat(scalar_first=True)


def smooth(x: np.ndarray, width: float) -> np.ndarray:
    return gaussian_filter1d(x, width, axis=0, mode="nearest")


def bounded_step(h: np.ndarray, g: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    free = np.arange(len(g))
    dx = np.zeros_like(g)
    for _ in range(5):
        dx[free] = np.linalg.solve(h[np.ix_(free, free)], (g - h @ dx)[free])
        hit = (dx[free] < lo[free]) | (dx[free] > hi[free])
        if not hit.any():
            break
        dx = dx.clip(lo, hi)
        free = free[~hit]
        dx[free] = 0
    return dx


def solve_hand(m: mj.MjModel, target: np.ndarray, side: int) -> np.ndarray:
    d = mj.MjData(m)
    ids = BODIES + side * 34
    q = d.qpos[8 + 29 * side : 37 + 29 * side]
    vel = slice(7 + 28 * side, 35 + 28 * side)
    lo, hi = m.jnt_range[3:25].T
    q[:] = 0
    q[3] = 1
    q[7] = 0.65
    mj.mj_kinematics(m, d)
    palm = [1, 5, 9, 13, 17]
    q[3:7] = quat(R.align_vectors(target[0, palm] - target[0, 0], d.xpos[ids[palm]])[0])
    q[:3] = target[0, 0]
    weights = np.ones((21, 1))
    weights[4::4] = 2.6
    jac = np.empty((21, 3, m.nv))
    path = []
    for frame, points in enumerate(target):
        last = q.copy()
        for _ in range(22 if frame == 0 else 6):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            for j, b in enumerate(ids):
                mj.mj_jacBody(m, d, jac[j], None, b)
            a = (jac[:, :, vel] * weights[:, :, None]).reshape(-1, 28)
            diff = ((points - d.xpos[ids]) * weights).ravel()
            g = a.T @ diff
            g[6:] += 0.014**2 * (last[7:] - q[7:]) - 0.003**2 * q[7:]
            h = a.T @ a + np.diag(np.repeat([0.2, 0.065, 0.021], [3, 3, 22]) ** 2)
            dx = bounded_step(
                h, g, np.r_[np.full(6, -0.3), lo - q[7:]], np.r_[np.full(6, 0.3), hi - q[7:]]
            )
            q[:3] += dx[:3]
            mj.mju_quatIntegrate(q[3:7], dx[3:6], 1.0)
            q[7:] = (q[7:] + dx[6:]).clip(lo, hi)
        path.append(q.copy())
    return np.array(path)


def plan(task: h2r_io.Task) -> np.ndarray:
    m = mj.MjModel.from_xml_path(str(task.scene_xml))
    paths = []
    for side, hand in enumerate(task.hand_sides):
        target = task.demo.hands[hand].joints_m[:, ORDER].astype(float)
        path = solve_hand(m, target, side)
        path = smooth(path, 1.05)
        path[:, 3:7] = quat(rot(path[:, 3:7]))
        paths.append(path)
    return np.stack(paths, axis=1)
