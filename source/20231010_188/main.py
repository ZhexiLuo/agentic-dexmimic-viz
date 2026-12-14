"""Bimanual position and pose tracking for TACO sequence 188."""
import argparse
import hashlib
from io import BytesIO
import socket
from pathlib import Path

import numpy as np
from h2r_io.client import receive, send, start_request


def targets(names: list[str], q: np.ndarray) -> dict:
    values = []
    for hand in q.reshape(2, 29):
        values.append(hand[:7].tolist())
        values.extend(hand[7:].tolist())
    return dict(zip(names, values, strict=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    path = Path(__file__).with_name("plan.npz")
    payload = path.read_bytes()
    plan = np.load(BytesIO(payload))
    commands = plan["commands"]
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        initial = targets(names, plan["initial"])
        send(stream, start_request(
            hello, method="codex-astra-6.3-dr",
            controller={"name": "Pinch IK", "sha256": hashlib.sha256(payload).hexdigest()},
            initial_robot={e["episode_id"]: initial for e in hello["episodes"]},
            control_dt_s=hello["dt_s"],
        ))
        while not (batch := receive(stream))["done"]:
            send(stream, {"type": "step", "commands": {
                f["episode_id"]: {"tick": f["tick"], "joint_targets": targets(names, commands[f["tick"]])}
                for f in batch["episodes"] if not f["done"]
            }})
        for frame in batch["episodes"]:
            print(frame["seed"], frame["reason"], frame.get("detail"))


if __name__ == "__main__":
    main()
