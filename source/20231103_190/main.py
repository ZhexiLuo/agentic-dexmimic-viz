"""Execute the fitted bimanual brush trajectory on the benchmark clock."""

import argparse
import hashlib
import socket
from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from h2r_io.client import receive, send, start_request
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation


def interpolate(model: mj.MjModel, poses: np.ndarray) -> np.ndarray:
    frames = np.arange(poses.shape[1])
    spline = CubicSpline(frames / 30, poses, axis=1, bc_type="clamped")
    sample = spline(np.arange(1041) / 300)
    q = np.tile(model.qpos0, (sample.shape[1], 1))
    for hand, start in zip(sample, (14, 43)):
        quat = Rotation.from_rotvec(hand[:, 3:6]).as_quat(scalar_first=True)
        q[:, start:start + 29] = np.c_[hand[:, :3] * 0.001, quat, hand[:, 6:]]
    return q


def inverse_dynamics(model: mj.MjModel, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    data = mj.MjData(model)
    velocity = np.zeros((len(q), model.nv))
    for i in range(len(q) - 1):
        mj.mj_differentiatePos(model, velocity[i + 1], 1 / 300, q[i], q[i + 1])
    acc = np.diff(velocity, axis=0, append=velocity[-1:]) * 300
    forces = np.empty_like(velocity)
    bias = np.empty(model.nv)
    for i, row in enumerate(q):
        data.qpos[:] = row
        data.qvel[:] = velocity[i]
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        mj.mj_comVel(model, data)
        mj.mj_makeM(model, data)
        mj.mj_mulM(model, data, forces[i], acc[i])
        mj.mj_rne(model, data, 0, bias)
        mj.mj_passive(model, data)
        forces[i] += bias - data.qfrc_gravcomp
    return velocity, forces


def plan(task, poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    model = mj.MjModel.from_xml_path(str(task.scene_xml))
    q = interpolate(model, poses)
    velocity, forces = inverse_dynamics(model, q)
    actions = q[:, 14:].reshape(-1, 2, 29).copy()
    initial = actions[0].copy()
    for h, side in enumerate(task.hand_sides):
        servo = task.robot.semantics["pose_servos"][f"{side}_wrist_joint"]
        v = velocity[:, 12 + 28*h:40 + 28*h]
        f = forces[:, 12 + 28*h:40 + 28*h]
        u = actions[:, h]
        u[:, :3] += (f[:, :3] + v[:, :3] * servo["kd_translation"]) / servo["kp_translation"]
        delta = (f[:, 3:6] + v[:, 3:6] * servo["kd_rotation"]) / servo["kp_rotation"]
        wrist = Rotation.from_quat(u[:, 3:7], scalar_first=True)
        u[:, 3:7] = (wrist * Rotation.from_rotvec(delta)).as_quat(scalar_first=True)
        fingers = slice(h * 22, (h + 1) * 22)
        u[:, 7:] += (f[:, 6:] - v[:, 6:] * model.actuator_biasprm[fingers, 2]) / model.actuator_gainprm[fingers, 0]
        u[:, 7:] = u[:, 7:].clip(*model.actuator_ctrlrange[fingers].T)
    # Lead by one physics tick to compensate for command delivery latency.
    return initial, actions[1:]


def targets(names: list[str], row: np.ndarray) -> dict:
    result = {}
    for h, hand in enumerate(row):
        j = h * 23
        result[names[j]] = hand[:7].tolist()
        result.update(zip(names[j + 1:j + 23], hand[7:].tolist()))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    path = Path(__file__).with_name("poses.npy")
    initial, actions = plan(h2r_io.load_task(args.task), np.load(path))
    digest = hashlib.sha256(actions.tobytes()).hexdigest()
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        pose = targets(names, initial)
        send(stream, start_request(
            hello, method="codex-astra-6.3-dr", controller={"sha256": digest},
            initial_robot={e["episode_id"]: pose for e in hello["episodes"]},
            control_dt_s=hello["dt_s"],
        ))
        frames = receive(stream)
        while not frames["done"]:
            commands = {}
            for frame in frames["episodes"]:
                if not frame["done"]:
                    tick = frame["tick"]
                    commands[frame["episode_id"]] = {
                        "tick": tick, "joint_targets": targets(names, actions[tick])
                    }
            send(stream, {"type": "step", "commands": commands})
            frames = receive(stream)


if __name__ == "__main__":
    main()
