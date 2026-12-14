"""Closed-loop wrist control of an airborne cuboid."""

import argparse
import hashlib
import socket
import sys
from contextlib import nullcontext
from pathlib import Path

import h2r_io
from control import Motion
from grasp import quat, solve
from h2r_io.client import receive, send, start_request
from pipe_stream import PipeStream


class Plan:
    def __init__(self, task):
        self.motion = Motion(task, solve(task), 13)
        self.names = task.robot.semantics["joint_names"]

    def targets(self, wrist, fingers):
        return dict(
            zip(self.names, [list(wrist), *fingers, [0.65, 0, 1.25, 1, 0, 0, 0], *([0.0] * 22)])
        )

    def command(self, frame):
        x, r = self.motion.command(
            frame["tick"] / 10,
            frame["bodies"]["object_cuboid"],
            frame["robot_q"][:7],
            frame["episode_id"],
        )
        return self.targets([*x, *quat(r)], self.motion.squeeze)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket")
    parser.add_argument("--stdio", action="store_true")
    parser.add_argument("--task", required=True)
    args = parser.parse_args()
    plan = Plan(h2r_io.load_task(args.task))
    pose = plan.targets(plan.motion.start[:7], plan.motion.start[7:])
    digest = hashlib.sha256(
        b"".join(
            Path(__file__).with_name(f).read_bytes()
            for f in ("grasp.py", "fit.py", "control.py", "main.py")
        )
    ).hexdigest()
    channel = (
        nullcontext(PipeStream(sys.stdin.buffer, sys.stdout.buffer))
        if args.stdio
        else socket.socket(socket.AF_UNIX)
    )
    with channel as stream:
        if args.socket:
            stream.connect(args.socket)
        hello = receive(stream)
        initial = {e["episode_id"]: pose for e in hello["episodes"]}
        send(
            stream,
            start_request(
                hello,
                method="contact-ik",
                controller={"source_sha256": digest},
                initial_robot=initial,
                control_dt_s=1 / 60,
                bodies=["object_cuboid"],
            ),
        )
        frames = receive(stream)
        while not frames["done"]:
            commands = {
                e["episode_id"]: {"tick": e["tick"], "joint_targets": plan.command(e)}
                for e in frames["episodes"]
                if not e["done"]
            }
            send(stream, {"type": "step", "commands": commands})
            frames = receive(stream)
        for e in frames["episodes"]:
            print(e["seed"], e["tick"], e["reason"], e.get("detail"), file=sys.stderr)


if __name__ == "__main__":
    main()
