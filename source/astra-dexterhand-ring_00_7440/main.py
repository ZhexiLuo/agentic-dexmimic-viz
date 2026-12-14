import argparse
import hashlib
import socket
from pathlib import Path

from control import Controller, Plan
from grasp import Reference
from h2r_io.client import receive, send, start_request


def targets(names, q):
    values = [q[:7].tolist(), *q[7:].tolist(), [0.5, 0.5, 1.2, 1, 0, 0, 0], *([0.0] * 22)]
    return dict(zip(names, values, strict=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    plan = Plan(Reference(args.task))
    root = Path(__file__).parent
    digest = hashlib.sha256(
        b"".join((root / f).read_bytes() for f in ("grasp.py", "track.py", "control.py", "main.py"))
    )
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        clients = {e["episode_id"]: Controller(plan) for e in hello["episodes"]}
        send(
            stream,
            start_request(
                hello,
                method="ring-grip",
                controller={"source_sha256": digest.hexdigest()},
                initial_robot={k: targets(names, plan.start) for k in clients},
                control_dt_s=1 / 100,
                bodies=["object_ring"],
            ),
        )
        while True:
            frame = receive(stream)
            if frame["done"]:
                for f in frame["episodes"]:
                    print(f["seed"], f["reason"], f["tick"])
                break
            commands = {}
            for f in frame["episodes"]:
                if not f["done"]:
                    k = f["episode_id"]
                    commands[k] = {"tick": f["tick"], "joint_targets": targets(names, clients[k].command(f))}
            send(stream, {"type": "step", "commands": commands})


if __name__ == "__main__":
    main()
