"""Execute bimanual wrist and finger targets on the benchmark clock."""

import argparse
import hashlib
import socket
from pathlib import Path

import numpy as np
from h2r_io.client import receive, send, start_request


def targets(names: list[str], pose: np.ndarray) -> dict:
    result = {}
    for j, q in zip((0, 23), pose.reshape(2, 29)):
        result[names[j]] = q[:7].tolist()
        result.update(zip(names[j + 1:j + 23], q[7:].tolist()))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    path = Path(__file__).with_name("plan.npz")
    plan = np.load(path)
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        initial = targets(names, plan["initial"])
        request = start_request(
            hello,
            method="codex-astra-6.3-dr",
            controller={"checkpoint": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
            initial_robot={e["episode_id"]: initial for e in hello["episodes"]},
            control_dt_s=hello["dt_s"],
        )
        send(stream, request)
        commands = [targets(names, pose) for pose in plan["q"]]
        while not (frames := receive(stream))["done"]:
            send(stream, {"type": "step", "commands": {
                frame["episode_id"]: {"tick": frame["tick"], "joint_targets": commands[frame["tick"]]}
                for frame in frames["episodes"] if not frame["done"]
            }})
        for frame in frames["episodes"]:
            print(frame["seed"], frame["tick"], frame["reason"])


if __name__ == "__main__":
    main()
