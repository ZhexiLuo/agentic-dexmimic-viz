"""Socket client for the cuboid trajectory."""
import argparse
from hashlib import sha256
from pathlib import Path
import socket

import h2r_io
from h2r_io.client import receive, send, start_request

from control import Tracker, plan
from grasp import REST


def targets(names, q):
    return dict(zip(names, [q[:7].tolist(), *q[7:].tolist(), REST, *([0.0]*22)], strict=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    parser.add_argument("--task", required=True, type=Path)
    args = parser.parse_args()
    trajectory = plan(h2r_io.load_task(args.task))
    digest = sha256(b"".join(f.read_bytes() for f in sorted(Path(__file__).parent.glob("*.py"))))
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        states = {e["episode_id"]: Tracker(trajectory) for e in hello["episodes"]}
        initial = {k: targets(names, s.q) for k, s in states.items()}
        send(stream, start_request(hello, method="pinch", controller={"sha256": digest.hexdigest()},
                                   initial_robot=initial, control_dt_s=2*hello["dt_s"], bodies=["object_cuboid"]))
        while not (frames := receive(stream))["done"]:
            commands = {}
            for frame in frames["episodes"]:
                if frame["done"]:
                    continue
                k = frame["episode_id"]
                tick = frame["tick"]
                q = states[k].command(tick, frame["bodies"]["object_cuboid"])
                commands[k] = {"tick": tick, "joint_targets": targets(names, q)}
            send(stream, {"type": "step", "commands": commands})


if __name__ == "__main__":
    main()
