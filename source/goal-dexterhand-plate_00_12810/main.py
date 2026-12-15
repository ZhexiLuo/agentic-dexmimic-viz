import argparse
import hashlib
import socket
from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from grasp import angle, grasp
from h2r_io.client import receive, send, start_request
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

TIPS = [4, 8, 12, 16, 20]
MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]


def limit(vectors: np.ndarray, radius: float | np.ndarray) -> np.ndarray:
    length = np.linalg.norm(vectors, axis=1)
    return vectors * np.minimum(1, radius / (length + 1e-6))[:, None]


def align(
    points: np.ndarray, wrist: R, target: np.ndarray, budget: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    # Work in millimeters. Reweight both mean distances to favor the larger normalized error.
    base = wrist.as_matrix() @ points.transpose(0, 2, 1)
    turn = np.zeros((len(target), 3))
    shift = np.zeros_like(turn)
    for _ in range(40):
        xyz = (R.from_rotvec(turn).as_matrix() @ base).transpose(0, 2, 1)
        residual = xyz + shift[:, None] - target
        distance = np.sqrt((residual**2).sum(-1) + 4)
        hand = distance.mean(1) / 37
        tips = distance[:, TIPS].mean(1) / 27
        weight = np.broadcast_to((hand**4 / 37 / 21)[:, None], distance.shape).copy()
        weight[:, TIPS] += (tips**4 / 27 / 5)[:, None]
        weight /= distance
        weight /= weight.sum(1, keepdims=True)
        gradient = residual * weight[:, :, None]
        pivot = (xyz * weight[:, :, None]).sum(1)
        step = -np.cross(xyz - pivot[:, None], gradient).sum(1) / 2200
        updated = limit(turn + limit(step, 0.16), budget)
        shift = limit(shift - 0.68 * (gradient.sum(1) + np.cross(updated - turn, pivot)), 36)
        turn = updated
    return turn, shift


def plan(task: h2r_io.Task) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    points, center, initial, squeeze = grasp(task.scene_xml)
    p, q = task.demo.part_pose("plate")
    plate = R.from_quat(q[:, [1, 2, 3, 0]])
    offset = R.from_euler("y", -0.54) * R.from_euler("z", np.pi / 2) * R.from_euler("y", -angle)
    wrist = plate * offset
    first = np.r_[p[0] - wrist[0].apply(center), wrist[0].as_quat(scalar_first=True)]
    reference = task.demo.hands["left"].joints_m[:, MANO]
    speed = (plate[1:] * plate[:-1].inv()).magnitude() * 30
    # Leave more angular headroom for the servo on fast turns.
    budget = np.deg2rad(np.clip(24 - 3.1 * gaussian_filter1d(np.r_[speed, speed[-1]], 3), 12, 22))
    centroids = np.tile(center, (len(p), 1))
    relative = R.identity(len(p))
    ramp = 1 - np.exp(-np.arange(len(p)) / 5.0)
    for step in range(3):
        rot0 = wrist * relative.inv()
        k = 1000 * (points[None, :, :] - centroids[:, None, :])
        turn, shift = align(k, rot0, 1000 * (reference - p[:, None]), budget)
        desired = R.from_rotvec(turn * ramp[:, None]) * rot0
        smooth = gaussian_filter1d(desired.as_matrix(), 2.5, axis=0, mode="nearest")
        path = p + 0.001 * shift * ramp[:, None]
        rot = R.from_matrix(smooth)
        pos = gaussian_filter1d(path, 2.5, axis=0, mode="nearest") - rot.apply(centroids)
        target, heading = feedforward(rot, pos)
        if step < 2:
            centroids, relative = predict(task, first, initial, squeeze, target, heading, offset)
    return first, initial, squeeze, target, heading


def predict(
    task: h2r_io.Task,
    first: np.ndarray,
    initial: np.ndarray,
    squeeze: np.ndarray,
    target: np.ndarray,
    heading: np.ndarray,
    offset: R,
) -> tuple[np.ndarray, R]:
    # Estimate grasp drift in a private nominal model with a three-tick delay.
    m = mj.MjModel.from_xml_path(str(task.scene_xml))
    data = mj.MjData(m)
    data.qpos[7:14] = first
    data.qpos[14:36] = initial
    data.qpos[36:39] = [0.65, 0.45, 1]
    data.ctrl[:22] = squeeze
    rv = np.zeros(3)
    states = []
    for i in range(len(target)):
        states.append(data.qpos[:14].copy())
        for j in range(10):
            index = max(i - int(j < 3), 0)
            data.qfrc_applied[6:9] = 300 * (target[index] - data.qpos[7:10]) - 62.43 * data.qvel[6:9]
            mj.mju_subQuat(rv, heading[index], data.qpos[10:14])
            data.qfrc_applied[9:12] = 20 * rv - 4.0714 * data.qvel[9:12]
            mj.mj_step(m, data)
    x = np.asarray(states)
    w = R.from_quat(x[:, 10:14], scalar_first=True)
    o = R.from_quat(x[:, 3:7], scalar_first=True)
    center = w.inv().apply(x[:, :3] - x[:, 7:10])
    error = (w.inv() * o * offset).as_rotvec()
    return gaussian_filter1d(center, 3, axis=0), R.from_rotvec(gaussian_filter1d(error, 3, axis=0))


def feedforward(rot: R, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Invert the nominal damped wrist servo with a short phase lead.
    omega = (rot[1:] * rot[:-1].inv()).as_rotvec() * 30
    vel = np.gradient(pos, 1 / 30, axis=0)
    acc = np.gradient(vel, 1 / 30, axis=0)
    omega = np.vstack([omega, omega[-1]])
    alpha = np.gradient(omega, 1 / 30, axis=0)
    target = pos + 0.23 * vel + 0.014 * acc + [0, 0, 0.0016]
    heading = R.from_rotvec(0.213 * omega + 0.011 * alpha) * rot
    return target, heading.as_quat(scalar_first=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    first, initial, squeeze, target, heading = plan(task)
    source = Path(__file__)
    digest = hashlib.sha256(source.read_bytes() + source.with_name("grasp.py").read_bytes()).hexdigest()
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        pose = dict.fromkeys(hello["joint_names"], 0.0)
        pose["right_wrist_joint"] = [0.65, 0.45, 1.0, 1.0, 0.0, 0.0, 0.0]
        joints = task.robot.semantics["hands"]["left"]["fingers"]["joints"]

        def command(wrist: np.ndarray, fingers: np.ndarray) -> dict:
            return pose | dict(zip(joints, fingers.tolist())) | {"left_wrist_joint": wrist.tolist()}

        start = command(first, initial)
        send(
            stream,
            start_request(
                hello,
                method="plate",
                controller={"sha256": digest},
                initial_robot={e["episode_id"]: start for e in hello["episodes"]},
                control_dt_s=1 / 30,
            ),
        )
        while not (frames := receive(stream))["done"]:
            commands = {}
            for frame in frames["episodes"]:
                if frame["done"]:
                    continue
                i = frame["tick"] // 10
                act = command(np.r_[target[i], heading[i]], squeeze)
                commands[frame["episode_id"]] = {"tick": frame["tick"], "joint_targets": act}
            send(stream, {"type": "step", "commands": commands})
        for frame in frames["episodes"]:
            print(frame["seed"], frame["reason"], frame["tick"])


if __name__ == "__main__":
    main()
