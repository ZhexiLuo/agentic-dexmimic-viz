"""Play the bimanual roller and kettle control plan at the task physics rate."""

import argparse
import hashlib
import socket
from pathlib import Path

import h2r_io
import numpy as np
from h2r_io.client import receive, send, start_request


def targets(names: list[str], poses: np.ndarray) -> dict:
    values = []
    for pose in poses:
        values.append(pose[:7].tolist())
        values.extend(pose[7:].tolist())
    return dict(zip(names, values, strict=True))


def run(stream: socket.socket, task: h2r_io.Task) -> None:
    hello = receive(stream)
    plan = Path(__file__).with_name("plan.npz")
    names = hello["joint_names"]
    with np.load(plan) as data:
        initial = targets(names, data["initial"])
        controls = data["targets"]

    send(stream, start_request(
        hello,
        method="codex-astra-6.3-dr",
        controller={
            "name": "Bimanual contact IK",
            "task_id": task.task_id,
            "sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
        },
        initial_robot={ep["episode_id"]: initial for ep in hello["episodes"]},
        control_dt_s=1 / 300,
    ))
    while not (frame := receive(stream))["done"]:
        commands = {}
        for episode in frame["episodes"]:
            if episode["done"]:
                continue
            tick = episode["tick"]
            commands[episode["episode_id"]] = {
                "tick": tick,
                "joint_targets": targets(names, controls[tick]),
            }
        send(stream, {"type": "step", "commands": commands})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    parser.add_argument("--task", required=True, type=Path)
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        run(stream, task)


if __name__ == "__main__":
    main()
