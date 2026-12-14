import argparse
import hashlib
import socket
import sys
from contextlib import nullcontext

import h2r_io
from h2r_io.client import receive, send, start_request
from plan import plan


class Pipe:
    def recv(self, count):
        return sys.stdin.buffer.read(count)

    def sendall(self, payload):
        sys.stdout.buffer.write(payload)
        sys.stdout.buffer.flush()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--socket")
    args = parser.parse_args()
    start, commands = plan(h2r_io.load_task(args.task))
    with (
        socket.socket(socket.AF_UNIX) if args.socket else nullcontext(Pipe())
    ) as stream:
        if args.socket:
            stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]

        def pose(q):
            return {
                names[0]: q[:7].tolist(),
                **dict(zip(names[1:23], q[7:].tolist())),
                names[23]: [0.0, 0.5, 1.4, 1.0, 0.0, 0.0, 0.0],
                **dict.fromkeys(names[24:], 0.0),
            }

        send(
            stream,
            start_request(
                hello,
                method="cuboid-grip",
                controller={
                    "plan_sha256": hashlib.sha256(
                        start.tobytes() + commands.tobytes()
                    ).hexdigest()
                },
                initial_robot={e["episode_id"]: pose(start) for e in hello["episodes"]},
                control_dt_s=hello["dt_s"] * 3,
                bodies=["object_cuboid"],
            ),
        )
        while not (frames := receive(stream))["done"]:
            send(
                stream,
                {
                    "type": "step",
                    "commands": {
                        f["episode_id"]: {
                            "tick": f["tick"],
                            "joint_targets": pose(commands[f["tick"]]),
                        }
                        for f in frames["episodes"]
                        if not f["done"]
                    },
                },
            )
        for f in frames["episodes"]:
            print(f["seed"], f["tick"], f["reason"], file=sys.stderr)


if __name__ == "__main__":
    main()
