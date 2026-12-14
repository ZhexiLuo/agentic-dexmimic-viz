import argparse
import hashlib
import socket
import sys
from contextlib import nullcontext

import h2r_io
from h2r_io.client import receive, send, start_request
from plan import plan


def named(names, row):
    values = row.tolist()
    return dict(zip(names, [values[:7], *values[7:29], values[29:36], *values[36:]]))


class Pipe:
    def sendall(self, data):
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()

    def recv(self, size):
        return sys.stdin.buffer.read(size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--socket")
    parser.add_argument("--stdio", action="store_true")
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    with nullcontext(Pipe()) if args.stdio else socket.socket(socket.AF_UNIX) as stream:
        if args.socket:
            stream.connect(args.socket)
        hello = receive(stream)
        period = hello["dt_s"] * 5
        initial, commands = plan(task, period)
        start = named(hello["joint_names"], initial)
        digest = hashlib.sha256(initial.tobytes() + commands.tobytes()).hexdigest()
        send(
            stream,
            start_request(
                hello,
                method="tripod",
                controller={"plan_sha256": digest},
                initial_robot={e["episode_id"]: start for e in hello["episodes"]},
                control_dt_s=period,
            ),
        )
        while True:
            frames = receive(stream)
            if frames["done"]:
                print(
                    [(f["seed"], f["tick"], f["reason"]) for f in frames["episodes"]],
                    file=sys.stderr,
                )
                break
            send(
                stream,
                {
                    "type": "step",
                    "commands": {
                        f["episode_id"]: {
                            "tick": f["tick"],
                            "joint_targets": named(
                                hello["joint_names"], commands[f["tick"] // 5]
                            ),
                        }
                        for f in frames["episodes"]
                        if not f["done"]
                    },
                },
            )


if __name__ == "__main__":
    main()
