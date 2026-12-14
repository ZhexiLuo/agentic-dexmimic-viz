import argparse
import socket

import h2r_io
from control import plan
from h2r_io.client import receive, send, start_request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    parser.add_argument("--task", required=True)
    args = parser.parse_args()
    initial, commands = plan(h2r_io.load_task(args.task))
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]

        def target(q):
            return dict(
                zip(
                    names,
                    [[0.62, -0.45, 1.0, 1.0, 0.0, 0.0, 0.0]]
                    + [0.0] * 22
                    + [q[:7].tolist()]
                    + q[7:].tolist(),
                )
            )

        send(
            stream,
            start_request(
                hello,
                method="tongs",
                controller={"type": "pinch"},
                initial_robot={
                    e["episode_id"]: target(initial) for e in hello["episodes"]
                },
                control_dt_s=hello["dt_s"] * 2,
            ),
        )
        while True:
            frames = receive(stream)
            if frames["done"]:
                print(frames)
                break
            send(
                stream,
                {
                    "type": "step",
                    "commands": {
                        e["episode_id"]: {
                            "tick": e["tick"],
                            "joint_targets": target(commands[e["tick"]]),
                        }
                        for e in frames["episodes"]
                        if not e["done"]
                    },
                },
            )


if __name__ == "__main__":
    main()
