"""Execute the bimanual pouring plan through the h2r-io socket protocol."""

import argparse
import hashlib
import socket
from pathlib import Path

import numpy as np
from h2r_io.client import receive, send, start_request


def joint_targets(names: list[str], row: np.ndarray) -> dict:
    left, right = row[:29].tolist(), row[29:].tolist()
    return dict(zip(names, [left[:7], *left[7:], right[:7], *right[7:]], strict=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    path = Path(__file__).with_name("plan.npz")
    with np.load(path) as plan:
        initial = plan["initial"]
        targets = plan["targets"]
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        pose = joint_targets(names, initial)
        send(stream, start_request(
            hello, method="codex-astra-6.3-dr",
            controller={"name": "Grasp IK and servo feedforward",
                        "plan_sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
            initial_robot={e["episode_id"]: pose for e in hello["episodes"]},
            control_dt_s=hello["dt_s"],
        ))
        frames = receive(stream)
        while not frames["done"]:
            tick = next(e["tick"] for e in frames["episodes"] if not e["done"])
            command = joint_targets(names, targets[tick])
            send(stream, {"type": "step", "commands": {
                e["episode_id"]: {"tick": tick, "joint_targets": command}
                for e in frames["episodes"] if not e["done"]
            }})
            frames = receive(stream)
        for episode in frames["episodes"]:
            print(episode["seed"], episode["reason"], episode["tick"])


if __name__ == "__main__":
    main()
