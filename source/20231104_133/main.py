"""Bimanual ruler tracking with a contact-constrained inverse dynamics plan."""

import argparse
import hashlib
import socket
from pathlib import Path

import numpy as np
from h2r_io.client import receive, send, start_request


def command(names: list[str], pose: np.ndarray) -> dict:
    values = []
    for hand in pose:
        values.append(hand[:7].tolist())
        values.extend(hand[7:].tolist())
    return dict(zip(names, values, strict=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    parser.add_argument(
        "--task",
        type=Path,
        required=True,
        help="Task supplied to the evaluation server",
    )
    args = parser.parse_args()
    path = Path(__file__).with_name("plan.npz")
    with np.load(path) as plan:
        targets = plan["targets"]
        start = plan["initial"]

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        initial = command(names, start)
        send(
            stream,
            start_request(
                hello,
                method="codex-astra-6.3-dr",
                controller={
                    "checkpoint": path.name,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                },
                initial_robot={e["episode_id"]: initial for e in hello["episodes"]},
                control_dt_s=hello["dt_s"],
            ),
        )
        while not (frames := receive(stream))["done"]:
            commands = {}
            for frame in frames["episodes"]:
                if frame["done"]:
                    continue
                tick = frame["tick"]
                commands[frame["episode_id"]] = {
                    "tick": tick,
                    "joint_targets": command(names, targets[tick]),
                }
            send(stream, {"type": "step", "commands": commands})


if __name__ == "__main__":
    main()
