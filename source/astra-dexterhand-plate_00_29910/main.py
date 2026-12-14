"""Run the plate controller against the benchmark socket."""

import argparse
import hashlib
import socket
from pathlib import Path

import numpy as np
from control import Plan
from h2r_io.client import receive, send, start_request


def run(path: Path, address: str) -> None:
    plan = Plan(path)
    digest = hashlib.sha256()
    for name in ["grasp.py", "grasp.npy", "control.py", "main.py"]:
        digest.update(Path(__file__).with_name(name).read_bytes())
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(address)
        hello = receive(stream)
        names = hello["joint_names"]

        def targets(q: np.ndarray) -> dict:
            return {
                names[0]: q[:7].tolist(),
                **dict(zip(names[1:23], q[7:].tolist())),
                names[23]: [0.6, 0.35, 1.25, 1.0, 0.0, 0.0, 0.0],
                **dict.fromkeys(names[24:], 0.0),
            }

        send(
            stream,
            start_request(
                hello,
                method="plate",
                controller={"sha256": digest.hexdigest()},
                initial_robot={
                    e["episode_id"]: targets(plan.start()) for e in hello["episodes"]
                },
                control_dt_s=1 / 60,
                bodies=["object_plate"],
            ),
        )
        frames = receive(stream)
        while not frames["done"]:
            commands = {
                f["episode_id"]: {
                    "tick": f["tick"],
                    "joint_targets": targets(plan.command(f)),
                }
                for f in frames["episodes"]
                if not f["done"]
            }
            send(stream, {"type": "step", "commands": commands})
            frames = receive(stream)
        for episode in frames["episodes"]:
            print(episode["seed"], episode["reason"], episode["tick"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, type=Path)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    run(args.task, args.socket)
