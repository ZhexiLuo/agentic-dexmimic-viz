"""Run the trajectory over the standard H2R client protocol."""

import argparse
import hashlib
import json
import socket
from pathlib import Path

from h2r_io.client import receive, send
from plan import Plan
from refine import apply


def targets(names, q):
    return dict(zip(names, [q[0, :7].tolist(), *q[0, 7:].tolist(), q[1, :7].tolist(), *q[1, 7:].tolist()]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    p = Plan(args.task)
    x, u = p.solve()
    u = apply(u, json.loads(Path(__file__).with_name("offsets.json").read_text()))
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        pose = targets(names, x[0])
        sha = hashlib.sha256(u.tobytes()).hexdigest()
        send(
            stream,
            dict(
                type="start",
                task_id=hello["task_id"],
                binding=dict(
                    demo_id=hello["demo_id"],
                    robot_id=hello["robot_id"],
                    method="transfer",
                    controller={"plan_sha256": sha},
                ),
                requirements=dict(bodies=[], contacts=False, control_dt_s=hello["dt_s"]),
                initial_robot={e["episode_id"]: pose for e in hello["episodes"]},
            ),
        )
        while True:
            frames = receive(stream)
            if frames["done"]:
                break
            commands = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                i = f["tick"]
                y = u[min(i + 1, len(u) - 1)]
                commands[f["episode_id"]] = dict(tick=i, joint_targets=targets(names, y))
            send(stream, dict(type="step", commands=commands))
        for e in frames["episodes"]:
            print(e["seed"], e["reason"], e["tick"])


if __name__ == "__main__":
    main()
