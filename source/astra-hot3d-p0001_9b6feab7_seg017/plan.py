"""Trajectory synthesis and inverse dynamics at the nominal physical parameters."""

import mujoco as mj
import numpy as np
from ik import TIPS, Hand, quat, rot, smooth
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation


def motion(hand: Hand, pos: np.ndarray, attitude: Rotation) -> np.ndarray:
    """Blend the object-relative grasp with the reach and table-clear release."""
    local = (hand.ref - pos[:, None]) @ attitude.as_matrix()
    grip = hand.grasp(local[13:28].mean(0))
    path = np.tile(grip, (len(pos), 1))
    frame = np.arange(len(pos))
    if hand.i == 1:
        weights = np.ones((21, 3))
        weights[TIPS] = 2.0
        for k in reversed(range(7)):
            init = hand.solve(local[k], weights, 8)
            mix = min(1.0, (7 - k) / 5)
            path[k] += mix * (init - grip)
    path[:, 0] += hand.sign * np.interp(frame, [0, 5, 8, 39, 46], [0.003, 0.003, 0, 0, 0.012])
    path[:, :3] = pos + attitude.apply(path[:, :3])
    path[:, 3:7] = quat(attitude * rot(path[:, 3:7]))
    weights = np.ones((21, 3))
    weights[TIPS] = 3.0
    first = 31 if hand.i else 39
    weights[0, 2] = 8.0
    hand.q[:] = path[first]
    for k in range(first, len(pos)):
        target = hand.ref[k].copy()
        target[:, 2] = np.maximum(target[:, 2], 0.769)
        target[TIPS, 2] = np.maximum(target[TIPS, 2], 0.78)
        target[0, 2] = max(target[0, 2], 0.785)
        sol = hand.solve(target, weights, 9)
        alpha = np.clip((k - first) / 10, 0, 1)
        if sol[3:7] @ path[k, 3:7] < 0:
            sol[3:7] *= -1
        path[k] = (1 - alpha) * path[k] + alpha * sol
    path[:, 3:7] *= np.cumprod(
        np.where(np.sum(path[:, 3:7] * np.roll(path[:, 3:7], 1, 0), 1) < 0, -1.0, 1.0)
    )[:, None]
    return smooth(path, 1.4)


def trajectory(task, m):
    pos, q = task.demo.part_pose("target")
    path = np.column_stack([motion(Hand(task, m, i), pos, rot(q)) for i in range(2)])
    t = np.arange(len(path))
    u = np.arange(t[-1] * 10 + 1) / 10
    states = CubicSpline(t, path, bc_type="clamped")(u)
    for start in [3, 32]:
        states[:, start : start + 4] = quat(rot(states[:, start : start + 4]))
    return states


def dynamics(task, m: mj.MjModel, states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project the desired pad loads into joint space on top of inverse dynamics."""
    d = mj.MjData(m)
    p, q = task.demo.part_pose("target")
    ts = np.arange(len(states)) / 10
    objects = CubicSpline(np.arange(len(p)), np.c_[p, q])(ts)
    objects[:, 3:] = quat(rot(objects[:, 3:]))
    full = np.c_[objects, states]
    v = np.zeros((len(ts), m.nv))
    for k in range(1, len(v) - 1):
        mj.mj_differentiatePos(m, v[k], 2 / 300, full[k - 1], full[k + 1])
    acc = np.gradient(v, axis=0) * 300
    forces = np.empty_like(v)
    for k, t in enumerate(ts):
        d.qpos[:] = full[k]
        d.qvel[:] = v[k]
        mj.mj_fwdPosition(m, d)
        mj.mj_fwdVelocity(m, d)
        mj.mj_mulM(m, d, forces[k], acc[k])
        forces[k] += d.qfrc_bias - d.qfrc_passive
        squeeze = np.interp(t, [0, 5, 8, 10, 33, 40, 44], [0, 0, 6, 9, 9, 4, 0])
        lift = np.interp(t, [0, 8, 11, 30, 35], [0, 0, 2.65, 2.4, 0])
        for i, sgn in enumerate([-1, 1]):
            f = -sgn * squeeze * d.xmat[1].reshape(3, 3)[:, 0] + [0, 0, lift]
            for j in [16, 22, 28]:
                b = j + 34 * i
                mj.mj_applyFT(m, d, f / 3, np.zeros(3), d.xpos[b], b, forces[k])
    return v[:, 6:], forces[:, 6:]


def commands(task) -> tuple[np.ndarray, np.ndarray]:
    """Invert the nominal position servos for one 300 Hz feedforward plan."""
    m = mj.MjModel.from_xml_path(str(task.scene_xml))
    path = trajectory(task, m)
    v, force = dynamics(task, m, path)
    ctrl = path.copy()
    for i in range(2):
        start = 29 * i
        x = ctrl[:, start : start + 29]
        vel = v[:, 28 * i : 28 * i + 28]
        f = force[:, 28 * i : 28 * i + 28]
        x[:, :3] += (f[:, :3] + 62.42 * vel[:, :3]) / 300
        delta = (f[:, 3:6] + 4.07 * vel[:, 3:6]) / 20
        x[:, 3:7] = quat(rot(x[:, 3:7]) * Rotation.from_rotvec(delta))
        a = slice(i * 22, i * 22 + 22)
        x[:, 7:] += (f[:, 6:] - m.actuator_biasprm[a, 2] * vel[:, 6:]) / m.actuator_gainprm[a, 0]
        x[:, 7:] = np.clip(x[:, 7:], *m.actuator_ctrlrange[a].T)
    return path, ctrl
