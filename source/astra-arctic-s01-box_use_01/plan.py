"""Bimanual retargeting for the free Sharpa hands."""

from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from grasp import schedule
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
KEYS = np.array(
    [4, 6, 8, 9, 11, 13, 14, 15, 17, 19, 20, 21, 23, 25, 26, 27, 29, 32, 33, 34, 36]
)
TIPS = [4, 8, 12, 16, 20]


def rot(q):
    return Rotation.from_quat(np.roll(q, -1, axis=-1))


def quat(r):
    return np.roll(r.as_quat(), 1, axis=-1)


def smooth(x, width):
    return gaussian_filter1d(x, width, axis=0, mode="nearest")


def fit(m, human, side):
    data = mj.MjData(m)
    bodies = KEYS + 34 * side
    offset = 8 + 29 * side
    dofs = slice(7 + 28 * side, 35 + 28 * side)
    pose = data.qpos[offset : offset + 29]
    vel = np.zeros(m.nv)
    bounds = m.actuator_ctrlrange[22 * side : 22 * side + 22]
    pose[:3] = 0
    pose[3:7] = (1, 0, 0, 0)
    pose[7:] = (
        [1, 0, 0.25, 0, 0.12] + [0.25, 0, 0.32, 0.15] * 3 + [0.1, 0.25, 0, 0.32, 0.15]
    )
    neutral = pose[7:].copy()
    mj.mj_kinematics(m, data)
    palm = [1, 5, 9, 13, 17]
    basis = data.xpos[bodies[palm]]
    pose[3:7] = quat(Rotation.align_vectors(human[0, palm] - human[0, 0], basis)[0])
    pose[:3] = human[0, 0]
    jac = np.zeros((21, 3, m.nv))
    w = np.ones((21, 1))
    w[TIPS] = 2.4
    w[0] = 1.5
    path = []
    reg = np.r_[[0.06] * 3, [0.02] * 3, [0.013] * 22]
    for frame, target in enumerate(human):
        prev = pose[7:].copy()
        for _ in range(14 if not frame else 5):
            mj.mj_kinematics(m, data)
            mj.mj_comPos(m, data)
            for j, body in enumerate(bodies):
                mj.mj_jacBody(m, data, jac[j], None, body)
            a = (jac[:, :, dofs] * w[:, :, None]).reshape(-1, 28)
            b = ((target - data.xpos[bodies]) * w).ravel()
            h = a.T @ a + np.diag(reg**2)
            f = a.T @ b
            f[6:] += 0.009**2 * (neutral - pose[7:]) + 0.012**2 * (prev - pose[7:])
            step = np.linalg.solve(h, f)
            for _ in range(2):
                limited = np.clip(pose[7:] + step[6:], *bounds.T) - pose[7:]
                active = np.flatnonzero(abs(limited - step[6:]) > 1e-7) + 6
                h[active] = np.eye(28)[active]
                f[active] = limited[active - 6]
                step = np.linalg.solve(h, f)
            vel[dofs] = step
            mj.mj_integratePos(m, data.qpos, vel, 0.8)
            pose[7:] = np.clip(pose[7:], *bounds.T)
        path.append(pose.copy())
    return np.array(path)


def trajectory(task, m):
    paths = []
    for side, name in enumerate(task.hand_sides):
        human = task.demo.hands[name].joints_m[:, MANO]
        q = fit(m, human, side)
        q = smooth(q, 1.25)
        q[:, 3:7] = quat(rot(q[:, 3:7]))
        paths.append(q)
    return np.stack(paths, axis=1)


def dynamics(m, q):
    v = np.zeros((len(q), 2, 28))
    for i in range(1, len(q) - 1):
        for j in range(2):
            v[i, j, :3] = (q[i + 1, j, :3] - q[i - 1, j, :3]) * 15
            mj.mju_subQuat(v[i, j, 3:6], q[i + 1, j, 3:7], q[i - 1, j, 3:7])
            v[i, j, 3:6] *= 15
            v[i, j, 6:] = (q[i + 1, j, 7:] - q[i - 1, j, 7:]) * 15
    a = np.gradient(v, axis=0) * 30
    d = mj.MjData(m)
    forces = np.zeros_like(v)
    for i in range(len(q)):
        d.qpos[8:] = q[i].ravel()
        d.qvel[7:] = v[i].ravel()
        mj.mj_fwdPosition(m, d)
        mj.mj_fwdVelocity(m, d)
        acc = np.r_[np.zeros(7), a[i].ravel()]
        tor = np.empty(m.nv)
        mj.mj_mulM(m, d, tor, acc)
        forces[i] = (tor + d.qfrc_bias - d.qfrc_passive)[7:].reshape(2, 28)
    forces[:, :, :3] += 62.42 * v[:, :, :3]
    forces[:, :, 3:6] += 4.066 * v[:, :, 3:6]
    forces[:, :, 6:] -= m.actuator_biasprm[:, 2].reshape(2, 22) * v[:, :, 6:]
    return v, forces


def build(path: Path):
    task = h2r_io.load_task(path)
    m = mj.MjModel.from_xml_path(str(task.scene_xml))
    q, w = schedule(trajectory(task, m), task.demo)
    v, f = dynamics(m, q)
    f[:, :, :6] += w
    f[:, :, 6:] /= m.actuator_gainprm[:, 0].reshape(2, 22)
    x, r = task.demo.part_pose("bottom")
    offset = rot(r[0]).inv().apply([-0.077, 0.126, -0.04])
    reference = np.c_[x + rot(r).apply(offset), r]
    return q, v, f, offset[None, :], reference
