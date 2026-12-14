"""Socket controller for the bimanual waffle iron task."""

import argparse
import hashlib
import socket
from pathlib import Path

import numpy as np
from h2r_io.client import receive, send, start_request
from track import correct


def named(names, q):
    out = {}
    for i, hand in enumerate(q):
        out[names[23 * i]] = hand[:7].tolist()
        out.update(zip(names[23 * i + 1 : 23 * i + 23], hand[7:].tolist()))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    path = Path(__file__).with_name("tracking.npz")
    plan = dict(np.load(path))
    cmd = plan["cmd"]
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        start = named(names, plan["start"])
        send(
            stream,
            start_request(
                hello,
                method="waffle-ik",
                controller={
                    "plan_sha256": hashlib.sha256(path.read_bytes()).hexdigest()
                },
                initial_robot={e["episode_id"]: start for e in hello["episodes"]},
                control_dt_s=hello["dt_s"] * 5,
                bodies=["object_bottom", "object_top"],
            ),
        )
        frames = receive(stream)
        while not frames["done"]:
            commands = {}
            for obs in frames["episodes"]:
                if obs["done"]:
                    continue
                tick = obs["tick"]
                q = cmd[min(tick + 5, len(cmd) - 1)].copy()
                if 250 < tick < 1550:
                    hands = np.array(obs["robot_q"]).reshape(2, 29)
                    obj = np.array(obs["bodies"]["object_bottom"])
                    q[:, :3] += correct(plan, tick, hands, obj).clip(-0.05, 0.05)
                commands[obs["episode_id"]] = {
                    "tick": tick,
                    "joint_targets": named(names, q),
                }
            send(stream, {"type": "step", "commands": commands})
            frames = receive(stream)
        print(frames)


if __name__ == "__main__":
    main()
