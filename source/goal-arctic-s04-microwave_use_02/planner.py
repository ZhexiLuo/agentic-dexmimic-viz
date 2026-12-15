import sys
from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
POINTS = np.array(
    [4, 6, 8, 9, 11, 13, 14, 15, 17, 19, 20, 21, 23, 25, 26, 27, 29, 32, 33, 34, 36]
) + np.array([[0], [34]])


def align(points: np.ndarray) -> Rotation:
    forward = points[[5, 9, 13, 17]].mean(0) - points[0]
    forward /= np.linalg.norm(forward)
    across = points[17] - points[5]
    normal = np.cross(across, forward)
    normal /= np.linalg.norm(normal)
    return Rotation.from_matrix(np.stack([normal, np.cross(forward, normal), forward], axis=1))


def solve_bounded(hessian: np.ndarray, rhs: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    # Freeze joints at the bound and re-solve for the remaining degrees of freedom.
    step = np.linalg.solve(hessian, rhs)
    active = np.zeros(28, dtype=bool)
    for _ in range(5):
        clipped = step[6:].clip(*bounds)
        if np.array_equal(clipped, step[6:]):
            break
        active[6:] |= clipped != step[6:]
        step[6:] = clipped
        free = ~active
        step[free] = np.linalg.solve(
            hessian[free][:, free], rhs[free] - hessian[free][:, active] @ step[active]
        )
    return step


def fit(model: mj.MjModel, targets: np.ndarray, side: int) -> np.ndarray:
    data = mj.MjData(model)
    bodies = POINTS[side]
    offset = 8 + side * 29
    pose = data.qpos[offset : offset + 29]
    velocity = np.zeros(model.nv)
    dofs = slice(7 + 28 * side, 35 + 28 * side)
    limits = model.jnt_range[3 + 23 * side : 25 + 23 * side].T
    mj.mj_kinematics(model, data)
    basis = align(data.xpos[bodies]).inv()
    pose[7:] = [1.1, 0, 0.3, 0, 0.25, *([0.2, 0, 0.4, 0.25] * 3), 0.1, 0.2, 0, 0.45, 0.2]
    jac = np.empty((21, 3, model.nv))
    weight = np.ones((21, 1))
    weight[4::4] = 2.5
    damping = np.diag([0.12] * 3 + [0.045] * 3 + [0.026] * 22) ** 2
    plan = []
    for frame, goal in enumerate(targets):
        palm = align(goal) * basis
        if frame == 0:
            pose[3:7] = palm.as_quat(scalar_first=True)
        pose[:3] = (
            goal[0] + palm.apply([0, 0, -0.02]) if not frame else pose[:3] + goal[0] - targets[frame - 1, 0]
        )
        prior = pose[7:].copy()
        for _ in range(30 if frame == 0 else 6):
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            for body, block in zip(bodies, jac):
                mj.mj_jacBody(model, data, block, None, body)
            J = (jac[:, :, dofs] * weight[:, :, None]).reshape(-1, 28)
            rhs = J.T @ ((goal - data.xpos[bodies]) * weight).ravel()
            rhs[6:] += 0.00026 * (prior - pose[7:])
            rhs[3:6] += 0.0012 * (Rotation.from_quat(pose[3:7], scalar_first=True).inv() * palm).as_rotvec()
            velocity[dofs] = solve_bounded(J.T @ J + damping, rhs, limits - pose[7:])
            mj.mj_integratePos(model, data.qpos, velocity, 0.8)
            pose[7:] = pose[7:].clip(*limits)
        plan.append(pose.copy())
    return np.array(plan)


def blend(hand: np.ndarray, poses: np.ndarray, times: list[int]) -> None:
    segment = slice(times[0], times[-1] + 1)
    weight = np.interp(np.arange(times[0], times[-1] + 1), times, [0, 1, 1, 0])[:, None]
    original = hand[segment]
    desired = poses[segment].copy()
    desired[:, 3:7] *= np.sign((original[:, 3:7] * desired[:, 3:7]).sum(1))[:, None]
    original += weight * (desired - original)
    original[:, 3:7] /= np.linalg.norm(original[:, 3:7], axis=1, keepdims=True)


def door_grasp(model: mj.MjModel, demo, hand: np.ndarray) -> None:
    p, quat = demo.part_pose("top")
    door = Rotation.from_quat(quat, scalar_first=True)
    points = demo.hands["left"].joints_m[73, MANO]
    goal = door[73].inv().apply(points - p[73])
    goal[4::4] = (
        np.array([[67, 132, -51], [54, 90, -41], [54, 90, -61], [61, 89, -80], [79, 85, -96]]) * 0.001
    )
    pinch = fit(model, np.repeat(goal[None], 10, axis=0), 0)[-1]
    pinch[:2] -= [0.006, 0.003]
    frames = np.arange(len(hand))
    for start, end in [(44, 166), (244, 391), (503, 649)]:
        offset = np.interp(frames, [start + 16, start + 32, end - 12, end], [0, -3, -3, 0])
        rotation = door * Rotation.from_euler("z", offset[:, None], degrees=True)
        poses = np.tile(pinch, (len(hand), 1))
        poses[:, 0] += np.interp(
            frames, [start - 7, start, start + 9, start + 12, end - 20], [0.035, 0.018, 0, 0, -0.005]
        )
        poses[:, :3] = p + rotation.apply(poses[:, :3])
        poses[:, 3:7] = (rotation * Rotation.from_quat(pinch[3:7], scalar_first=True)).as_quat(
            scalar_first=True
        )
        closure = np.interp(
            frames, [start - 13, start - 2, start + 10, end, end + 8], [0, -0.14, 0.17, 0.17, 0]
        )
        poses[:, [7, 12, 16]] += closure[:, None]
        blend(hand, poses, [start - 7, start + 1, end, end + 10])


def approach(hand: np.ndarray, door: Rotation) -> None:
    frames = np.arange(len(hand))
    for begin, end in [(44, 166), (244, 391)]:
        w = np.interp(
            frames,
            [begin - 7, begin, begin + 7, begin + 14, begin + 26, end - 46, end - 10, end, end + 9],
            [0, 0.65, 1, 1, 0.4, 0.3, 0.2, 0, 0],
        )
        x = np.interp(
            frames,
            [begin, begin + 5, begin + 11, begin + 28, end - 4, end + 4],
            [0, -0.014, -0.014, -0.0029, -0.0029, 0],
        )
        hand[:, :3] += door.apply(np.column_stack([x, w * 0.0026, w * 0]))
        ramp = [begin - 7, begin + 1, begin + 8, begin + 13, end - 1, end + 9]
        hand[:, 7] += np.interp(frames, ramp, [0, -0.21, -0.21, -0.018, -0.018, 0])
        hand[:, [12, 16]] += np.interp(frames, ramp, [0, -0.084, -0.084, -0.018, -0.018, 0])[:, None]
        turn = Rotation.from_euler("z", 0.02 * w[:, None])
        hand[:, 3:7] = (turn * Rotation.from_quat(hand[:, 3:7], scalar_first=True)).as_quat(scalar_first=True)


def support(hands: np.ndarray, pose: np.ndarray) -> np.ndarray:
    frames = np.arange(len(pose))
    rot = Rotation.from_quat(pose[:, 3:7], scalar_first=True)
    hands[:, 0, :3] += (
        rot.apply(np.array([0, 1, 0]))
        * np.interp(frames, [429, 439, 455, 463, 475, 485], [0, 0.012, 0.01, 0.035, 0.03, 0])[:, None]
    )
    hands[:, 1, 2] += np.interp(frames, [457, 465, 472, 480], [0, -0.050, -0.051, 0])
    shift = np.interp(frames, [431, 440, 456, 464, 477, 486], [0, 0.3, 0.5, 1, 1, 0])
    hands[:, 0, :3] += rot.apply([-0.005, -0.006, 0]) * shift[:, None]
    hands[:, 0, 2] += np.interp(frames, [454, 463, 476, 486], [0, 0.003, 0.003, 0])
    return hands


def generate(task_path: str) -> tuple[np.ndarray, np.ndarray]:
    task = h2r_io.load_task(task_path)
    model = mj.MjModel.from_xml_path(str(task.scene_xml))
    demo = task.demo
    hands = np.stack(
        [fit(model, demo.hands[s].joints_m[:, MANO], k) for k, s in enumerate(task.hand_sides)], axis=1
    )
    door_grasp(model, demo, hands[:, 0])
    approach(hands[:, 0], Rotation.from_quat(demo.part_pose("top")[1], scalar_first=True))
    p, quat = demo.part_pose("bottom")
    base = np.column_stack([p, quat])
    return support(hands, base), base


if __name__ == "__main__":
    hands, base = generate(sys.argv[1])
    np.save(Path(__file__).with_name("plan.npy"), np.column_stack([hands.reshape(len(base), -1), base]))
