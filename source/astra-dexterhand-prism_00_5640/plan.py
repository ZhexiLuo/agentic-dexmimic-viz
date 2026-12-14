from pathlib import Path

import mujoco as mj
import numpy as np
from grasp import Rotation, quat, solve, wrist_frame
from scipy.ndimage import gaussian_filter1d

POINTS = [
    3,
    5,
    7,
    8,
    10,
    12,
    13,
    14,
    16,
    18,
    19,
    20,
    22,
    24,
    25,
    26,
    28,
    31,
    32,
    33,
    35,
]
MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
CENTERS = [24, 71, 118, 163, 212, 261, 313, 390, 449, 543, 596]


def smooth(a, sigma):
    return gaussian_filter1d(a, sigma, axis=0, mode="nearest")


def motion(task, grip):
    n = len(task.demo.time_s)
    hold = grip[3:] + np.array(
        [0.01, 0.024, 0.06, 0, 0.07]
        + [0.08, 0, 0.12, 0.13] * 3
        + [0, 0.08, 0, 0.12, 0.13]
    )
    ctrl = np.tile(hold, (n * 10, 1))
    phase = np.zeros(n)
    data = [
        np.load(Path(__file__).with_name(name + ".npz"))
        for name in ["forward", "reverse"]
    ]
    for i, center in enumerate(CENTERS):
        move = data[int(i >= 5)]
        start = center - 12
        u = move["ctrl"]
        stop = min(start * 10 + len(u), len(ctrl))
        ctrl[start * 10 : stop] = u[: stop - start * 10]
        curve = np.median(move["poses"][:, :, 5], axis=0)
        sign = 1 if i < 5 else -1
        phase += np.interp(
            np.arange(n) - start, np.arange(26), np.r_[0, curve[:24], 120 * sign]
        )
    return ctrl, phase


def predict_points(task, ctrl, grip):
    m = mj.MjModel.from_xml_path(str(task.scene_xml))
    x = mj.MjData(m)
    x.qpos[7:14] = [0, 0, 1, 1, 0, 0, 0]
    pos = []
    for v in smooth(ctrl, 13)[np.maximum(0, np.arange(0, len(ctrl), 10) - 16)]:
        x.qpos[14:36] = v
        mj.mj_kinematics(m, x)
        pos.append(x.xpos[POINTS] - [0, 0, 1])
    return np.array(pos)


def frame_targets(task, points, phase):
    p, q = task.demo.part_pose("prism")
    h = task.demo.hands["left"].joints_m[:, MANO]
    exact = wrist_frame(q) * Rotation.from_euler("y", -phase[:, None], degrees=True)
    center = np.array([0.039, -0.0075, 0.121])
    weights = np.array([1] + [1.0, 1.0, 1.0, 8.0] * 5)
    source = points - center
    target = h - p[:, None]
    mean_s = np.sum(source * weights[None, :, None], 1) / (weights.sum() + 16)
    mean_t = np.sum(target * weights[None, :, None], 1) / (weights.sum() + 16)
    cross = (target - mean_t[:, None]).transpose(0, 2, 1) @ (
        source * weights[None, :, None]
    )
    U, _, V = np.linalg.svd(cross + 0.029 * exact.as_matrix())
    r = Rotation.from_matrix(U @ V)
    delta = (exact.inv() * r).as_rotvec()
    r = exact * Rotation.from_rotvec(
        delta / np.maximum(1, np.linalg.norm(delta, axis=1, keepdims=True) / 0.37)
    )
    pos = p + mean_t - r.apply(center + mean_s)
    return pos, r


def servo(pos, r):
    p = smooth(pos, 3)
    v = np.gradient(p, axis=0) * 30
    goal = p + 0.226 * v + 0.011 * np.gradient(v, axis=0) * 30 + [0, 0, 0.003]
    orient = Rotation.from_quat(
        smooth(
            r.as_quat(canonical=False)
            * np.cumprod(
                np.r_[1, np.sign((r.as_quat()[1:] * r.as_quat()[:-1]).sum(1))]
            )[:, None],
            3,
        )
    )
    omega = (orient[1:] * orient[:-1].inv()).as_rotvec() * 30
    omega = np.vstack((omega, omega[-1]))
    aim = (
        Rotation.from_rotvec(0.217 * omega + 0.010 * np.gradient(omega, axis=0) * 30)
        * orient
    )
    return goal, aim


def generate(task):
    grip = solve(task)
    p, q = task.demo.part_pose("prism")
    ctrl, phase = motion(task, grip)
    points = predict_points(task, ctrl, grip)
    pos, r = frame_targets(task, points, phase)
    goal, aim = servo(pos, r)
    first = wrist_frame(q[0])
    initial = np.r_[p[0] - first.apply(grip[:3] * 0.001), quat(first), grip[3:]]
    return initial, ctrl, goal, aim, phase
