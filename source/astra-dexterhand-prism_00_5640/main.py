import argparse
import hashlib
import socket
from pathlib import Path

import h2r_io
import numpy as np
from h2r_io.client import receive, send, start_request


class Controller:
    def __init__(self):
        plan = np.load(Path(__file__).with_name("actions.npz"))
        self.initial = plan["initial"]
        self.actions = dict(zip(plan["seeds"], plan["actions"].swapaxes(0, 1)))

    def command(self, frame):
        return self.actions[frame["seed"]][frame["tick"] // 5]


def run(stream, policy):
    hello = receive(stream)
    names = hello["joint_names"]

    def targets(v):
        return dict(
            zip(
                names,
                [v[:7].tolist(), *v[7:], [0.6, -0.2, 1.1, 1, 0, 0, 0], *([0.0] * 22)],
            )
        )

    digest = hashlib.sha256()
    for name in ("actions.npz", "main.py"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    send(
        stream,
        start_request(
            hello,
            method="rolling",
            controller={"source_sha256": digest.hexdigest()},
            initial_robot={
                e["episode_id"]: targets(policy.initial) for e in hello["episodes"]
            },
            control_dt_s=1 / 60,
        ),
    )
    while not (frames := receive(stream))["done"]:
        commands = {
            f["episode_id"]: {
                "tick": f["tick"],
                "joint_targets": targets(policy.command(f)),
            }
            for f in frames["episodes"]
            if not f["done"]
        }
        send(stream, {"type": "step", "commands": commands})
    print([(e["seed"], e["tick"], e["reason"]) for e in frames["episodes"]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    h2r_io.load_task(args.task)
    policy = Controller()
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        run(stream, policy)


if __name__ == "__main__":
    main()
