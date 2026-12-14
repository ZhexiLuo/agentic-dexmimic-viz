import argparse
import socket
from pathlib import Path

from h2r_io import client
from plan import build


def named(names, q):
    values = {}
    for i, hand in enumerate(q):
        keys = names[23 * i : 23 * i + 23]
        values[keys[0]] = hand[:7].tolist()
        values.update(zip(keys[1:], hand[7:].tolist()))
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    poses, targets = build(args.task)
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = client.receive(stream)
        names = hello["joint_names"]
        ticks = client.control_ticks(hello, 1 / 30)
        initial = named(names, poses[0])
        commands = [named(names, q) for q in targets]
        client.send(
            stream,
            client.start_request(
                hello,
                method="edge-grip",
                controller={"name": "edge-grip"},
                initial_robot={e["episode_id"]: initial for e in hello["episodes"]},
                control_dt_s=1 / 30,
            ),
        )
        frames = client.receive(stream)
        while not frames["done"]:
            client.send(
                stream,
                {
                    "type": "step",
                    "commands": {
                        f["episode_id"]: {
                            "tick": f["tick"],
                            "joint_targets": commands[f["tick"] // ticks],
                        }
                        for f in frames["episodes"]
                        if not f["done"]
                    },
                },
            )
            frames = client.receive(stream)
        for f in frames["episodes"]:
            print(f["seed"], f["tick"], f["reason"])


if __name__ == "__main__":
    main()
