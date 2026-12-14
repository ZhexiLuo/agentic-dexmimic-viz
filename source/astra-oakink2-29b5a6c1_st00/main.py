import argparse
import socket
from pathlib import Path

import numpy as np
from h2r_io.client import receive, send, start_request
from plan import build


def named(names, x):
    values = []
    for q in x.reshape(2, 29):
        values.extend([q[:7].tolist(), *q[7:].tolist()])
    return dict(zip(names, values))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    initial, u = build(args.task)
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        h = receive(stream)
        pose = named(h["joint_names"], initial)
        send(
            stream,
            start_request(
                h,
                method="rim",
                controller={"name": "bimanual-ik"},
                initial_robot={e["episode_id"]: pose for e in h["episodes"]},
                control_dt_s=2 * h["dt_s"],
            ),
        )
        while not (frames := receive(stream))["done"]:
            commands = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                t = f["time_s"] * 30 + 0.5
                k = min(int(t), len(u) - 2)
                x = u[k] + min(t - k, 1) * (u[k + 1] - u[k])
                for q in x.reshape(2, 29):
                    q[3:7] /= np.linalg.norm(q[3:7])
                commands[f["episode_id"]] = {"tick": f["tick"], "joint_targets": named(h["joint_names"], x)}
            send(stream, {"type": "step", "commands": commands})
        for f in frames["episodes"]:
            print(f["seed"], f["reason"], f["tick"])


if __name__ == "__main__":
    main()
