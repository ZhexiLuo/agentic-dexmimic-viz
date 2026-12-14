"""Online controller for the toothpaste and toothbrush sequence."""

import argparse
import hashlib
import socket
from pathlib import Path

import h2r_io
from grasp import Hand
from h2r_io.client import receive, send, start_request
from trajectory import HZ, trajectory


def named(names: list, pair: list) -> dict:
    values = []
    for q in pair:
        values.extend([q[:7].tolist(), *q[7:].tolist()])
    return dict(zip(names, values))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    plans = [trajectory(Hand(task, side)) for side in task.hand_sides]
    files = sorted(Path(__file__).parent.glob("*.py"))
    digest = hashlib.sha256(b"".join(path.read_bytes() for path in files)).hexdigest()
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        start = named(names, [p[0] for p in plans])
        initial = {e["episode_id"]: start for e in hello["episodes"]}
        send(
            stream,
            start_request(
                hello,
                method="grip",
                controller={"source_sha256": digest},
                initial_robot=initial,
                control_dt_s=2 / HZ,
            ),
        )
        while not (frames := receive(stream))["done"]:
            commands = {}
            for f in frames["episodes"]:
                if not f["done"]:
                    tick = f["tick"]
                    targets = [
                        plan[1][min(tick + 2, len(plan[1]) - 1)] for plan in plans
                    ]
                    commands[f["episode_id"]] = {
                        "tick": tick,
                        "joint_targets": named(names, targets),
                    }
            send(stream, {"type": "step", "commands": commands})
        for frame in frames["episodes"]:
            print(frame["seed"], frame["tick"], frame["reason"], frame.get("detail"))


if __name__ == "__main__":
    main()
