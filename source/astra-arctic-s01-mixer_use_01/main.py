"""Socket controller for the mixer trajectory."""

import argparse
import hashlib
import socket
from pathlib import Path

import numpy as np
from feedback import control
from h2r_io.client import receive, send, start_request


def named(names: list[str], q: np.ndarray) -> dict:
    values = []
    for hand in q.reshape(2, 29):
        values.append(hand[:7].tolist())
        values.extend(hand[7:].tolist())
    return dict(zip(names, values, strict=True))


def run(address: str) -> None:
    path = Path(__file__).with_name("plan.npz")
    plan = np.load(path)
    q, cmd, path_ref = plan["q"], plan["cmd"], plan["path"]
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(address)
        hello = receive(stream)
        names = hello["joint_names"]
        pose = named(names, q[0])
        send(
            stream,
            start_request(
                hello,
                method="mixer-ik",
                controller={
                    "plan_sha256": hashlib.sha256(path.read_bytes()).hexdigest()
                },
                initial_robot={e["episode_id"]: pose for e in hello["episodes"]},
                control_dt_s=2 * hello["dt_s"],
                bodies=["object_bottom", "object_top"],
            ),
        )
        while True:
            msg = receive(stream)
            if msg["done"]:
                for e in msg["episodes"]:
                    print(e["seed"], e["tick"], e["reason"])
                break
            commands = {}
            for e in msg["episodes"]:
                if e["done"]:
                    continue
                tick = e["tick"]
                target = control(
                    q,
                    cmd,
                    path_ref,
                    tick,
                    np.asarray(e["robot_q"]),
                    np.asarray(e["bodies"]["object_bottom"][:7]),
                )
                commands[e["episode_id"]] = {
                    "tick": tick,
                    "joint_targets": named(names, target),
                }
            send(stream, {"type": "step", "commands": commands})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    run(parser.parse_args().socket)
