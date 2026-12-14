"""Bounded hand alignment in the object frame."""

import mujoco as mj
import numpy as np
from grasp import BODIES, MANO, rotation
from scipy.spatial.transform import Rotation as R


def cloud(task, grasp):
    a, b, c, _ = grasp
    m = mj.MjModel.from_xml_path(str(task.scene_xml))
    data = mj.MjData(m)
    data.qpos[7:36] = np.r_[a, b.as_quat(scalar_first=True), c]
    mj.mj_kinematics(m, data)
    return data.xpos[BODIES]


def targets(task):
    p, q = task.demo.part_pose("cuboid")
    return (task.demo.hands["left"].joints_m[:, MANO] - p[:, None]) @ rotation(q).as_matrix()


def cap(x, size):
    return x * np.minimum(1, size / np.maximum(1e-10, np.linalg.norm(x, axis=-1, keepdims=True)))


def fit(shape, ref, rad=0.36, limit=0.036):
    tip = np.arange(21) % 4 == 0
    tip[0] = False
    weight = np.ones((len(ref), 21, 1))
    weight[:, tip] = 4.0
    # Start from a reweighted rigid fit, giving more weight to reaching fingertips.
    for _ in range(5):
        w = weight / weight.sum(1, keepdims=True)
        src = (shape * w).sum(1)
        dst = (ref * w).sum(1)
        cov = ((ref - dst[:, None]) * w).transpose(0, 2, 1) @ shape
        U, _, V = np.linalg.svd(cov)
        U[:, :, 2] *= np.linalg.det(U @ V)[:, None]
        r = R.from_rotvec(cap(R.from_matrix(U @ V).as_rotvec(), rad))
        t = cap(dst - r.apply(src), limit)
        cur = shape @ r.as_matrix().transpose(0, 2, 1) + t[:, None]
        dist = np.linalg.norm(cur - ref, axis=-1)
        hand = dist.mean(1)
        finger = dist[:, tip].mean(1)
        weight = 1.0 / (0.012 + dist[:, :, None])
        weight[:, tip] *= (
            1 + np.clip((finger / 0.03 / (hand / 0.04)) ** 3 * 4, 0.2, 12)[:, None, None]
        )
    # Project pose updates onto translation and rotation balls around the reference.
    for step in range(26):
        diff = cur - ref
        norm = np.sqrt((diff**2).sum(-1) + 0.004**2)
        score = norm.mean(1) / 0.04
        tips = norm[:, tip].mean(1) / 0.03
        share = (1 + np.exp(np.clip(18 * (score - tips), -40, 40))) ** -1
        weight = np.broadcast_to(((1 - share) / 21)[:, None], norm.shape).copy()
        weight[:, tip] += share[:, None] * (4 / 3) / 5
        grad = diff * (weight / norm)[:, :, None]
        dt = grad.sum(1)
        dw = np.cross(cur - t[:, None], grad).sum(1)
        rate = 0.015 * (1 - 0.75 * step / 26)
        t = cap(t - rate * dt, limit)
        r = R.from_rotvec(cap((R.from_rotvec(-rate * dw / 0.004) * r).as_rotvec(), rad))
        cur = shape @ r.as_matrix().transpose(0, 2, 1) + t[:, None]
    dist = np.linalg.norm(cur - ref, axis=-1)
    return t, r, dist.mean(1), dist[:, tip].mean(1)
