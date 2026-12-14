"""Wrist trajectories and finger commands at the simulation rate."""

import numpy as np
from grasp import Hand, quat, rotation
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

HZ = 300


def smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    return gaussian_filter1d(x, sigma, axis=0, mode="nearest")


def continuous(q: np.ndarray) -> np.ndarray:
    signs = np.where((q[1:] * q[:-1]).sum(1) < 0, -1, 1)
    return q * np.cumprod(np.r_[1, signs])[:, None]


def blend(t: np.ndarray, start: float, stop: float) -> np.ndarray:
    x = np.clip((t - start) / (stop - start), 0, 1)
    return (x * x * (3 - 2 * x))[:, None]


def approach(h: Hand, q: np.ndarray, path: np.ndarray) -> None:
    t = np.arange(len(path))
    # Approximate the small roll of the brush as it settles on the support.
    settled = R.from_euler("y", 5, degrees=True) * h.rot[0]
    offset = np.array([0.00045, 0, -0.00018])
    start = np.r_[
        h.pos[0] + offset + settled.apply(q[:3]),
        quat(settled * rotation(q[3:7])),
        q[7:],
    ]
    path[:52] = start
    opened = h.squeeze(q, 0.011)
    path[:52, 7:] += (1 - blend(t[:52], 40, 49)) * (opened - q[7:])
    path[:48, :1] += 0.052 * (1 - blend(t[:48], 28, 45))
    # Work backwards to keep the approach in the same IK branch as the pinch.
    pose = path[31].copy()
    for i in range(31, -1, -1):
        pose = h.fit(pose, h.human[i], 12, damping=3)
        path[i] = pose
    sign = np.sign(path[31, 3:7] @ start[3:7])
    path[:32, 3:7] *= sign
    for i in range(24, 32):
        x = blend(np.array([i]), 24, 32)[0, 0]
        alt = path[32].copy()
        alt[:3] += h.human[i, 0] - h.human[32, 0]
        path[i] += x * (alt - path[i])
    arc = blend(t, 24, 30) * (1 - blend(t, 31, 37))
    path[:, :3] += arc * [-0.006, -0.012, 0.028]


def trajectory(h: Hand) -> tuple:
    q = h.solve()
    closed = h.squeeze(q)
    t = np.arange(len(h.pos))
    path = np.column_stack(
        [
            h.pos + h.rot.apply(q[:3]),
            quat(h.rot * rotation(q[3:7])),
            np.tile(q[7:], (len(t), 1)),
        ]
    )
    if h.right:
        approach(h, q, path)
        path[:, 7:] += blend(t, 47, 51) * (closed - q[7:])
    else:
        path[:, 7:] = closed
    path[:, 3:7] = continuous(path[:, 3:7])
    path = smooth(path, 1.6)
    path = CubicSpline(t, path)(np.arange(t[-1] * 10 + 1) / 10)
    pos = path[:, :3]
    rot = rotation(path[:, 3:7])
    initial = np.r_[pos[0], quat(rot[0]), path[0, 7:] if h.right else q[7:]]
    v = np.gradient(pos, axis=0) * HZ
    w = (rot[1:] * rot[:-1].inv()).as_rotvec() * HZ
    w = np.vstack([w, w[-1]])
    # Invert nominal wrist spring and damping for the smoothed motion.
    force = np.gradient(v, axis=0) * HZ * 3.25 + 62.4 * v
    force[:, 2] += 0.18 * blend(np.arange(len(pos)), 510, 570)[:, 0] if h.right else 1.2
    tau = np.gradient(w, axis=0) * HZ * 0.2 + 4.06 * w
    target = np.column_stack(
        [
            pos + force / 300,
            quat(R.from_rotvec(tau / 20) * rot),
            path[:, 7:] + np.gradient(path[:, 7:], axis=0) * HZ * 0.04,
        ]
    )
    return initial, target
