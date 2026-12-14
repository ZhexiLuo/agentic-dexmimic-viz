"""Run the controller through the h2r evaluation protocol."""

import argparse
import hashlib
import socket
from pathlib import Path

import h2r_io
import numpy as np
from grasp import Tracking, carry, support
from h2r_io.client import receive, send, start_request
from ik import plan, quat, rot
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import RotationSpline

STEP = 5


def command_path(task: h2r_io.Task, path: np.ndarray) -> np.ndarray:
    time = task.demo.time_s
    t = np.arange(0, time[-1], STEP / 300) + (STEP - 1) / 600 + 1 / 120
    result = []
    for i, servo in enumerate(task.robot.semantics["pose_servos"].values()):
        x = CubicSpline(time, path[:, i, :3])
        r = RotationSpline(time, rot(path[:, i, 3:7]))
        f = CubicSpline(time, path[:, i, 7:])
        p = x(t) + (servo["kd_translation"] * x(t, 1) + 3.25 * x(t, 2)) / 300
        offset = (servo["kd_rotation"] * r(t, 1) + 0.207 * r(t, 2)) / 20
        offset *= np.minimum(1.0, 3.05 / (np.linalg.norm(offset, axis=1, keepdims=True) + 1e-9))
        q = quat(r(t) * R.from_rotvec(offset))
        result.append(np.c_[p, q, f(t) + 0.045 * f(t, 1)])
    return np.stack(result, axis=1)


def targets(names: list[str], q: np.ndarray) -> dict:
    values = []
    for hand in q:
        values.extend([hand[:7].tolist(), *hand[7:].tolist()])
    return dict(zip(names, values))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    path = carry(task, plan(task))
    controls = command_path(task, path)
    support(task, path, controls, STEP)
    tracking = Tracking(task, path, STEP)
    digest = hashlib.sha256(
        b"".join(
            Path(__file__).with_name(name).read_bytes() for name in ("ik.py", "grasp.py", "main.py")
        )
    ).hexdigest()
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        initial = targets(names, path[0])
        send(
            stream,
            start_request(
                hello,
                method="espresso",
                controller={"sha256": digest},
                initial_robot={e["episode_id"]: initial for e in hello["episodes"]},
                bodies=["object_bottom"],
                control_dt_s=STEP / 300,
            ),
        )
        while True:
            frames = receive(stream)
            if frames["done"]:
                for frame in frames["episodes"]:
                    print(frame["seed"], frame["reason"], frame["tick"])
                break
            commands = {}
            for frame in frames["episodes"]:
                if not frame["done"]:
                    tick = frame["tick"]
                    cmd = tracking.correct(
                        controls[tick // STEP], tick // STEP, frame["bodies"]["object_bottom"]
                    )
                    commands[frame["episode_id"]] = {"tick": tick, "joint_targets": targets(names, cmd)}
            send(stream, {"type": "step", "commands": commands})


if __name__ == "__main__":
    main()
