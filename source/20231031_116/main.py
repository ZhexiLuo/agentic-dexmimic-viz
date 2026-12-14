"""Play a bimanual grip and pour trajectory on the benchmark servo clock."""

import argparse
import hashlib
import socket
from pathlib import Path

import h2r_io
import numpy as np
from h2r_io.client import receive, send, start_request


def joint_targets(task, trajectory: np.ndarray) -> list[dict]:
    hands = task.robot.semantics["hands"]
    targets = []
    for frame in trajectory:
        command = {}
        for side, action in zip(task.hand_sides, frame, strict=True):
            wrist, = hands[side]["arm"]["joints"]
            command[wrist] = action[:7].tolist()
            command.update(zip(hands[side]["fingers"]["joints"], action[7:].tolist(), strict=True))
        targets.append(command)
    return targets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    plan = Path(__file__).with_name("targets.npz")
    with np.load(plan) as data:
        targets = joint_targets(task, np.stack([data[s] for s in task.hand_sides], axis=1))
    controller = {"checkpoint": plan.name, "sha256": hashlib.sha256(plan.read_bytes()).hexdigest()}
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        initial = {ep["episode_id"]: targets[0] for ep in hello["episodes"]}
        send(stream, start_request(hello, method="griptrack", controller=controller,
                                   initial_robot=initial, control_dt_s=hello["dt_s"]))
        while not (frame := receive(stream))["done"]:
            commands = {
                ep["episode_id"]: {"tick": ep["tick"], "joint_targets": targets[ep["tick"]]}
                for ep in frame["episodes"] if not ep["done"]
            }
            send(stream, {"type": "step", "commands": commands})
        for ep in frame["episodes"]:
            print(ep["seed"], ep["tick"], ep["reason"])


if __name__ == "__main__":
    main()
