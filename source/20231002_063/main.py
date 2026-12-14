"""Replay the optimized bimanual targets at the 300 Hz physics rate."""

import argparse
import hashlib
import json
import socket
from pathlib import Path

import numpy as np
from h2r_io.client import receive, send, start_request


def named_targets(names: list[str], row: np.ndarray) -> dict:
    left, right = row.reshape(2, 29).tolist()
    values = [left[:7], *left[7:], right[:7], *right[7:]]
    return dict(zip(names, values, strict=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    task = json.loads((args.task / "task.json").read_text())
    plan = Path(__file__).with_name("plan.npz")
    data = np.load(plan)
    controller = {
        "checkpoint": plan.name,
        "sha256": hashlib.sha256(plan.read_bytes()).hexdigest(),
        "task_id": task["task_id"],
        "completed_iterations": 0,
    }
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        start = named_targets(names, data["start"])
        actions = [named_targets(names, row) for row in data["actions"]]
        send(stream, start_request(
            hello, method="grip-track", controller=controller,
            initial_robot={e["episode_id"]: start for e in hello["episodes"]},
            control_dt_s=hello["dt_s"],
        ))
        while not (frames := receive(stream))["done"]:
            commands = {
                e["episode_id"]: {"tick": e["tick"], "joint_targets": actions[e["tick"]]}
                for e in frames["episodes"] if not e["done"]
            }
            send(stream, {"type": "step", "commands": commands})
        for episode in frames["episodes"]:
            print(episode["seed"], episode["tick"], episode["reason"])


if __name__ == "__main__":
    main()
