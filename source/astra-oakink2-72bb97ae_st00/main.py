import argparse
import hashlib
from pathlib import Path
import socket
import sys
from contextlib import nullcontext

from h2r_io.client import receive, send, start_request
from plan import plan


def named(names, x):
    return dict(zip(names, [x[:7].tolist(), *x[7:29].tolist(), x[29:36].tolist(), *x[36:].tolist()]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket")
    parser.add_argument("--stdio", action="store_true")
    parser.add_argument("--task", type=Path, required=True)
    args = parser.parse_args()
    initial, targets = plan(args.task)
    if args.stdio:
        from pair import Pipes

        connection = nullcontext(Pipes(sys.stdin.buffer, sys.stdout.buffer))
    else:
        connection = socket.socket(socket.AF_UNIX)
    with connection as stream:
        if args.socket:
            stream.connect(args.socket)
        hello = receive(stream)
        pose = named(hello["joint_names"], initial)
        commands = [named(hello["joint_names"], x) for x in targets]
        send(
            stream,
            start_request(
                hello,
                method="bottle-ik",
                controller={"sha256": hashlib.sha256(targets.tobytes()).hexdigest()},
                initial_robot={ep["episode_id"]: pose for ep in hello["episodes"]},
                control_dt_s=1 / 30,
            ),
        )
        msg = receive(stream)
        while not msg["done"]:
            send(
                stream,
                {
                    "type": "step",
                    "commands": {
                        f["episode_id"]: {"tick": f["tick"], "joint_targets": commands[f["tick"] // 10]}
                        for f in msg["episodes"]
                        if not f["done"]
                    },
                },
            )
            msg = receive(stream)
        for ep in msg["episodes"]:
            print(ep["seed"], ep["tick"], ep["reason"], ep.get("detail"), file=sys.stderr)


if __name__ == "__main__":
    main()
