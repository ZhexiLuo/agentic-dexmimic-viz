"""Object-frame eyeglass manipulation with two floating Sharpa hands."""

from pathlib import Path

import mujoco as mj
import numpy as np
from grasp import ORDER, Hand, R, quat, rotation
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d


def interp(frames, knots, values):
    return np.stack([np.interp(frames, knots, v) for v in np.array(values).T], axis=-1)


def resample(x: np.ndarray, width: float) -> np.ndarray:
    smoothed = gaussian_filter1d(x, width, axis=0, mode="nearest")
    return CubicSpline(np.arange(len(x)), smoothed)(np.arange((len(x) - 1) * 10 + 1) / 10)


def sample(poses: np.ndarray) -> np.ndarray:
    x = resample(poses, 1.45)
    x[:, 3:7] = quat(rotation(x[:, 3:7]))
    return x


def wrist(y: np.ndarray) -> np.ndarray:
    """Invert the nominal pose servo, including an approximate hand COM offset."""
    dt = 1 / 300
    r = rotation(y[:, 3:7])
    p = y[:, :3]
    v = np.diff(p, axis=0) / dt
    w = (r[:-1].inv() * r[1:]).as_rotvec() / dt
    v = np.vstack([v, v[-1]])
    w = np.vstack([w, w[-1]])
    acc = np.gradient(v, dt, axis=0)
    alpha = np.gradient(w, dt, axis=0)
    off = np.array([0.007, -0.003, 0.022])
    arm = r.apply(np.tile(off, (len(p), 1)))
    comacc = acc + r.apply(np.cross(alpha, off) + np.cross(w, np.cross(w, off)))
    dx = (62.42 * v + 3.25 * comacc) / 300
    dr = (4.066 * w + 0.208 * alpha + r.inv().apply(np.cross(arm, 3.25 * acc))) / 20
    return np.column_stack([p + dx, quat(r * R.from_rotvec(dr))])


def free_approach(hand: Hand, world: np.ndarray) -> np.ndarray:
    poses = []
    x = None
    for i, goal in enumerate(world[:56]):
        x = hand.fit(goal, x, iterations=32 if i == 0 else 6)
        if i and x[3:7] @ poses[-1][3:7] < 0:
            x[3:7] *= -1
        poses.append(x)
    return np.array(poses)


def pickup(hand: Hand, local: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    target = local[13].copy()
    target[4::4] = (
        np.array([[69, -14, -45], [62, 20, -67], [65, 20, -44], [70, 21, -22], [83, 34, -16]])
        * 0.001
    )
    w = np.ones(21)
    w[4::4] = [8, 8, 8, 8, 2]
    pose = hand.fit(target, w=w)
    forces = np.array([1, -0.32, -0.38, -0.30])[:, None] * np.array([0, 1.0, 0]) * 10
    return pose, hand.preload(pose, forces)


def left_path(hand, local, p, r, params, phases):
    pose, pre = pickup(hand, local)
    pose[:3] += params[:3] * 0.001
    pose[7:] = (pose[7:] + params[3:25]).clip(hand.lo, hand.hi)
    initial = np.r_[p[0] + r[0].as_matrix() @ pose[:3], quat(r[0] * rotation(pose[3:7])), pose[7:]]
    # Phase columns are object-frame rotation vectors (degrees) and lateral shift (mm).
    mid = params[42:50].reshape(2, 4) + [[0, 0, -13, 6], [0, 0, -22, 10]]
    knots = [0, 7, 13, 20, 30, 54, 74, 120, 149, 185, 200, 219]
    values = [
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, -1, 0],
        *mid,
        mid[1],
        *np.repeat(phases, 2, axis=0),
    ]
    bias = interp(np.arange(len(p)), knots, values)
    tilt = R.from_rotvec(np.radians(bias[:, :3]))
    off = np.zeros_like(p)
    off[:, 0] = bias[:, 3] * 0.001
    pivot = np.array([0.068, 0.002, -0.045])
    pos = p + r.apply(pivot + tilt.apply(pose[:3] - pivot) + off)
    path = sample(np.column_stack([pos, quat(r * tilt * rotation(pose[3:7]))]))
    target = pose[7:] + pre
    target[:17] += params[25:42]
    fingers = pose[7:] + np.clip(np.arange(len(path))[:, None] / 16, 0, 1) * (target - pose[7:])
    return initial, path, fingers


def right_path(hand, world, local, p, r):
    base = free_approach(hand, world)
    rest = local[60:67].mean(0) * 0.68 + local[75:140].mean(0) * 0.32
    rest[4::4] = (
        np.array(
            [[-66, -17, -48], [-70, 21, -61], [-84, 16, -38], [-99, -12, -21], [-117, -36, -17]]
        )
        * 0.001
    )
    w = np.ones(21)
    w[4::4] = [7, 7, 5, 3, 3]
    pose = hand.fit(rest, w=w)
    shift = (
        interp(
            np.arange(len(p)),
            [40, 46, 49, 52, 54, 57, 60],
            [
                [0, 0, 0],
                [-6, -88, -10],
                [-12, -45, -5],
                [-15, -24, -4],
                [-15, -11, -2],
                [-9, 0, 0],
                [0, 0, 0],
            ],
        )
        * 0.001
    )
    path = np.column_stack(
        [
            p + r.apply(pose[:3] + shift),
            quat(r * rotation(pose[3:7])),
            np.tile(pose[7:], (len(p), 1)),
        ]
    )
    free = sample(base)[::10]
    alpha = np.clip((np.arange(len(free)) - 42) / 8, 0, 1)[:, None]
    path[:56, 3:7] *= np.sign(np.sum(path[:56, 3:7] * free[:, 3:7], 1))[:, None]
    path[:56] = free + alpha * (path[:56] - free)
    for i in range(56, len(path)):
        if path[i, 3:7] @ path[i - 1, 3:7] < 0:
            path[i, 3:7] *= -1
    y = sample(path)
    fingers = y[:, 7:] + np.gradient(y[:, 7:], axis=0) * 300 * (
        -hand.m.actuator_biasprm[22:, 2] / hand.m.actuator_gainprm[22:, 0]
    )
    pre = hand.preload(pose, np.array([[0, 1, 0], [0.2, -0.8, 0], [0.25, -0.2, 0], [0, 0, 0]]))
    fingers += (
        np.interp(np.arange(len(y)) * 0.1, [43, 47, 55, 59, 62], [0, -1, -1, 2, 6])[:, None] * pre
    )
    return base[0], y[:, :7], fingers


def compensate(path, p, r, delta, angle, roll, lift):
    frames = np.arange(len(p))
    offset = (
        interp(
            frames,
            [0, 60, 76, 185, 200, 219],
            [[0, 0, 0]] * 2 + [delta] * 2 + [[0, delta[1], 0]] * 2,
        )
        * 0.001
    )
    offset[:, 1] += np.interp(frames, [0, 211, 219], [0, 0, lift]) * 0.001
    correction = interp(
        frames,
        [65, 100, 148, 199, 211, 217],
        [
            [0, 0, 0],
            [angle * 0.35, 0, -roll * 0.5],
            [angle, 0, -roll],
            [angle, 0, -roll],
            [angle * 0.8, 0, -roll],
            [angle * 0.7, 0, -roll],
        ],
    )
    axis = R.from_rotvec(np.radians(correction))
    pivot = np.array([0, 0, -0.045])
    # Apply the same correction to both wrists about the center between the temples.
    ref = path[::10]
    pos = p + r.apply(pivot + axis.apply(r.inv().apply(ref[:, :3] - p) - pivot) + offset)
    rt = r * axis * r.inv() * rotation(ref[:, 3:7])
    dy = resample(pos - ref[:, :3], 1.35)
    dr = resample((rt * rotation(ref[:, 3:7]).inv()).as_rotvec(), 1.35)
    return np.column_stack([path[:, :3] + dy, quat(R.from_rotvec(dr) * rotation(path[:, 3:7]))])


PHASES = [[4, 17, -66, 9], [1, 10, -66, 10], [1, 1, -61, 8]]
ADJUST = ([-1, -10, -1], 15, 5, 16)


def plan(task, params=None, phases=PHASES, adjust=ADJUST) -> tuple[np.ndarray, np.ndarray]:
    """Return the initial joint poses and a shared 300 Hz target sequence."""
    if params is None:
        params = np.load(Path(__file__).with_name("grip.npy"))
    model = mj.MjModel.from_xml_path(str(task.scene_xml))
    p, q = task.demo.part_pose("target")
    r = rotation(q)
    initial, targets = [], []
    for k, side in enumerate(task.hand_sides):
        hand = Hand(model, k)
        world = task.demo.hands[side].joints_m[:, ORDER]
        local = (world - p[:, None]) @ r.as_matrix()
        if k == 0:
            start, path, fingers = left_path(hand, local, p, r, params, phases)
        else:
            start, path, fingers = right_path(hand, world, local, p, r)
        initial.append(start)
        targets.append(np.column_stack([wrist(compensate(path, p, r, *adjust)), fingers]))
    return np.array(initial), np.stack(targets, axis=1)
