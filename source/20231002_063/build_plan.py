"""Rebuild the tick targets from the fitted handle grasp and the demonstration."""

import argparse
from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from posture import fit_hand

DT = 1 / 300
FRAMES = np.arange(85)
TICKS = np.arange(841) * DT


def interpolate(values: np.ndarray, sigma: float, clamped: bool = True) -> np.ndarray:
    smooth = gaussian_filter1d(values, sigma, axis=0, mode="nearest")
    if clamped:
        smooth[0] = values[0]
    return CubicSpline(FRAMES / 30, smooth, bc_type="clamped" if clamped else "not-a-knot")(TICKS)


def transition(start: int) -> np.ndarray:
    t = np.clip((FRAMES - start) / (58 - start), 0, 1)
    return (t * t * (3 - 2 * t))[:, None]


def wrist_targets(position: np.ndarray, rotation: Rotation) -> np.ndarray:
    q = rotation.as_quat(scalar_first=True)
    q[1:] *= np.cumprod(np.sign((q[1:] * q[:-1]).sum(1)))[:, None]
    pos = interpolate(position, 1.05)
    rot = Rotation.from_quat(interpolate(q, 1.05), scalar_first=True)

    velocity = np.diff(pos, axis=0, prepend=pos[:1]) / DT
    omega = np.vstack([np.zeros(3), (rot[:-1].inv() * rot[1:]).as_rotvec() / DT])
    acc = np.diff(velocity, axis=0, append=velocity[-1:]) / DT
    alpha = np.diff(omega, axis=0, append=omega[-1:]) / DT

    # Invert the wrist PD law, removing the payload as the fingers release.
    mass = np.interp(TICKS * 30, [0, 53, 58, 84], [0.4, 0.4, 0, 0])[:, None]
    force = (3.246 + mass) * acc + 62.413 * velocity + mass * [0, 0, 9.81]
    offset = (0.211 * alpha + 4.06153 * omega) / 20
    offset /= np.maximum(1, np.linalg.norm(offset, axis=1, keepdims=True) / 2.94)
    goal = rot * Rotation.from_rotvec(offset)
    return np.column_stack([pos + force / 300, goal.as_quat(scalar_first=True)])


def finger_targets(model: mj.MjModel, grip: np.ndarray, free: np.ndarray) -> np.ndarray:
    flex = [0.115, 0, 0.175, 0.06]
    squeeze = [0.065, 0, 0.1, 0, 0.2] + flex * 3 + [0] + flex
    limits = model.actuator_ctrlrange[22:].T
    hold = (grip + squeeze).clip(*limits)
    joints = interpolate(hold + (free - hold) * transition(52), 0.74)
    velocity = np.gradient(joints, DT, axis=0)
    acc = np.gradient(velocity, DT, axis=0)
    correction = model.dof_armature[46:] * acc - model.actuator_biasprm[22:, 2] * velocity
    return (joints + correction / model.actuator_gainprm[22:, 0]).clip(*limits)


def build(task, grasp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    model = mj.MjModel.from_xml_path(str(task.scene_xml))
    left = fit_hand(task, "left")
    right = fit_hand(task, "right")
    left_targets = interpolate(left, 0.8, clamped=False)
    left_rot = Rotation.from_quat(left_targets[:, 3:7], scalar_first=True)
    left_targets[:, 3:7] = left_rot.as_quat(scalar_first=True)
    left_targets[:, 7:] = left_targets[:, 7:].clip(*model.actuator_ctrlrange[:22].T)

    xyz, q = task.demo.part_pose("tool")
    tool = Rotation.from_quat(q, scalar_first=True)
    pos = xyz + tool.apply(grasp[:3])
    rot = tool * Rotation.from_rotvec(grasp[3:6])
    start = np.r_[left[0], pos[0], rot[0].as_quat(scalar_first=True), grasp[6:]]

    free = Rotation.from_quat(right[:, 3:7], scalar_first=True)
    weight = transition(51)
    pos += (right[:, :3] - pos) * weight
    rot = rot * Rotation.from_rotvec((rot.inv() * free).as_rotvec() * weight)
    wrist = wrist_targets(pos, rot)
    fingers = finger_targets(model, grasp[6:], right[:, 7:])
    return start, np.column_stack([left_targets, wrist, fingers])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    grasp = np.load(Path(__file__).with_name("grip.npy"))
    start, actions = build(h2r_io.load_task(args.task), grasp)
    np.savez(args.output, start=start, actions=actions)


if __name__ == "__main__":
    main()
