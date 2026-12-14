from pathlib import Path

import mujoco as mj
import numpy as np
from grasp import grasp, separation
from kinematics import TIPS, Hand, quaternion, reference, rotation
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


def smooth(x, sigma):
    return gaussian_filter1d(x, sigma, axis=0, mode="nearest")


def ramp(t, start, end):
    return (1 - np.cos(np.pi * np.clip((t - start) / (end - start), 0, 1))) / 2


def left_hand(h: Hand, left: np.ndarray) -> np.ndarray:
    t = np.arange(len(left))
    near = ramp(t, 185, 240) - ramp(t, 645, 693)
    target = smooth(left, 1.6) + near[:, None, None] * [-0.018, -0.014, 0.004]
    target[:, :, 2] += np.maximum(0.763 - target[:, :, 2].min(1), 0)[:, None]
    nodes = np.unique(np.r_[t[::4], t[-1]])
    q = h.fit(target[0], constraints=separation)
    poses = []
    for i in nodes:
        prev = q
        q = h.fit(
            target[i], q, 6, constraints=separation, prior=(np.full(22, 0.012), prev)
        )
        if q[3:7] @ prev[3:7] < 0:
            q[3:7] *= -1
        poses.append(q)
    return smooth(np.stack([np.interp(t, nodes, v) for v in np.array(poses).T], 1), 1.8)


def opening(h: Hand, q: np.ndarray, target: np.ndarray, start: bool):
    """Hold the wrist fixed while opening selected fingers in the object frame."""
    pose = q.copy()
    pose[2] += 1.5
    active = np.arange(15 if start else 6, 28)
    indices = TIPS[2:] if start else TIPS
    for _ in range(28):
        x = h.forward(pose)
        a = np.vstack([h.jac(h.bodies[i], x[i])[:, active] for i in indices])
        e = (target - x[indices]).ravel()
        dx = np.linalg.solve(a.T @ a + np.eye(len(active)) * 0.0005, a.T @ e)
        pose[active + 1] += np.clip(dx, -0.09, 0.09)
        pose[7:] = np.clip(pose[7:], *h.limits)
    return pose[7:] - q[7:]


def right_hand(h: Hand, right: np.ndarray, p: np.ndarray, r: Rotation) -> np.ndarray:
    local = (right - p[:, None]) @ r.as_matrix()
    q, u = grasp(h, local)
    approach = local[0, TIPS[2:]].copy()
    approach[:, 1] = np.maximum(approach[:, 1], 0.004)
    approach[:, 2] += 1.5
    opened = opening(h, q, approach, True)
    release = np.array(
        [
            [0.041, 0.018, 0.005],
            [-0.035, 0.004, 0.023],
            [-0.035, 0.004, 0],
            [-0.035, 0.004, -0.020],
            [-0.05, 0.010, -0.041],
        ]
    )
    released = opening(h, q, release + [0, 0, 1.5], False)
    t = np.arange(len(p))
    near = ramp(t, 250, 310) - ramp(t, 632, 680)
    pos = smooth(p, 3.5) + near[:, None] * [0.009, -0.011, 0.005]
    pos[:15] = p[0]
    pos[:, 2] = np.maximum(pos[:, 2], p[0, 2])
    rot = rotation(smooth(quaternion(r), 3.5))
    rot = r[0] * Rotation.from_rotvec(
        (r[0].inv() * rot).as_rotvec() * ramp(t, 14, 42)[:, None]
    )
    close = ramp(t, 5, 21)
    squeeze = ramp(t, 22, 38) - ramp(t, 793, 803)
    joints = q[7:] + (1 - close[:, None]) * opened + squeeze[:, None] * u
    joints += ramp(t, 799, 814)[:, None] * released
    pos += ramp(t, 808, 823)[:, None] * [0.012, -0.009, 0.006]
    return np.c_[pos + rot.apply(q[:3]), quaternion(rot * rotation(q[3:7])), joints]


def command(q: np.ndarray, limits: np.ndarray) -> np.ndarray:
    """Lead each wrist servo with velocity and smoothed acceleration."""
    p, r = q[:, :3], rotation(q[:, 3:7])
    dp = np.gradient(p, axis=0) * 30
    w = (r[:-1].inv() * r[1:]).as_rotvec() * 30
    w = np.vstack((w, w[-1]))
    pt = p + 0.218 * dp + 0.011 * smooth(np.gradient(dp, axis=0) * 30, 2)
    rt = r * Rotation.from_rotvec(
        0.205 * w + 0.01 * smooth(np.gradient(w, axis=0) * 30, 2)
    )
    return np.c_[pt, quaternion(rt), np.clip(q[:, 7:], *limits)]


def build(task: Path) -> tuple[np.ndarray, np.ndarray]:
    model = mj.MjModel.from_xml_path(str(task / "scene.xml"))
    left, right, p, r = reference(task)
    lh, rh = Hand(model, "left"), Hand(model, "right")
    ql = left_hand(lh, left)
    qr = right_hand(rh, right, p, r)
    ql[:, 3:7] = quaternion(rotation(ql[:, 3:7]))
    return np.stack((ql, qr), 1), np.stack(
        (command(ql, lh.limits), command(qr, rh.limits)), 1
    )
