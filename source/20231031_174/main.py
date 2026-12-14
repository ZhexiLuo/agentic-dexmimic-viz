"""Bimanual wrist feedforward and finger position control for TACO 174."""

import argparse
import hashlib
import socket
from pathlib import Path

import h2r_io
import numpy as np
from h2r_io.client import receive, send


def targets(names: list[str], row: np.ndarray) -> dict:
    result = {}
    for k in (0, 1):
        start = 29 * k
        result[names[k * 23]] = row[start:start + 7].tolist()
        result.update(zip(names[k * 23 + 1:k * 23 + 23], row[start + 7:start + 29].tolist()))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    parser.add_argument("--task", required=True, type=Path)
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    artifact = Path(__file__).with_name("track.npz")
    trajectory = np.load(artifact)
    names = task.robot.semantics["joint_names"]
    initial = targets(names, trajectory["initial"])
    commands = [targets(names, row) for row in trajectory["cmd"]]
    controller = {"name": "Bimanual grasp IK", "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest()}
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        send(stream, {
            "type": "start", "task_id": task.task_id,
            "binding": {"demo_id": task.demo.demo_id, "robot_id": task.robot.robot_id,
                        "method": "codex-astra-6.3-dr", "controller": controller},
            "requirements": {"bodies": [], "contacts": False, "control_dt_s": hello["dt_s"]},
            "initial_robot": {e["episode_id"]: initial for e in hello["episodes"]},
        })
        frames = receive(stream)
        while not frames["done"]:
            send(stream, {"type": "step", "commands": {
                f["episode_id"]: {"tick": f["tick"], "joint_targets": commands[f["tick"] + 1]}
                for f in frames["episodes"] if not f["done"]}})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(f["seed"], f["tick"], f["reason"], f.get("detail"))


if __name__ == "__main__":
    main()
