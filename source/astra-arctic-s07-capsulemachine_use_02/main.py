import argparse
import hashlib
import socket
from pathlib import Path

import numpy as np
from h2r_io.client import receive, send, start_request
from plan import build


def pack(names: list[str], q: np.ndarray) -> dict:
    values = []
    for hand in q.tolist():
        values.extend([hand[:7], *hand[7:]])
    return dict(zip(names, values))


def run(task: Path, address: str) -> None:
    initial, commands = build(task)
    digest = hashlib.sha256(initial.tobytes() + commands.tobytes()).hexdigest()
    with socket.socket(socket.AF_UNIX) as channel:
        channel.connect(address)
        hello = receive(channel)
        names = hello["joint_names"]
        poses = {e["episode_id"]: pack(names, initial) for e in hello["episodes"]}
        send(
            channel,
            start_request(
                hello,
                method="capsule-ik",
                controller={"plan_sha256": digest},
                initial_robot=poses,
                control_dt_s=5 * hello["dt_s"],
            ),
        )
        while True:
            frames = receive(channel)
            if frames["done"]:
                for f in frames["episodes"]:
                    print(f["seed"], f["tick"], f.get("reason"), f.get("detail"))
                break
            actions = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                t = (f["tick"] + 5) / 10
                i = int(t)
                q = commands[i].copy()
                if i + 1 < len(commands):
                    other = commands[i + 1].copy()
                    sign = np.sign(np.sum(q[:, 3:7] * other[:, 3:7], axis=1))
                    other[:, 3:7] *= sign[:, None]
                    q += (t - i) * (other - q)
                    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
                actions[f["episode_id"]] = {
                    "tick": f["tick"],
                    "joint_targets": pack(names, q),
                }
            send(channel, {"type": "step", "commands": actions})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    run(args.task, args.socket)
