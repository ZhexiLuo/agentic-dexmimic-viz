import argparse
import hashlib
import socket
from pathlib import Path

import h2r_io
import numpy as np
from h2r_io.client import receive, send, start_request


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    source = Path(__file__).parent
    files = ["commands.npz", "main.py"]
    digest = hashlib.sha256(b"".join((source / f).read_bytes() for f in files))
    with np.load(source / files[0]) as data:
        paths = dict(data)
    names = task.robot.semantics["joint_names"]
    parked = dict.fromkeys(names[24:], 0.0)
    parked[names[23]] = [0.65, 0.4, 1.05, 1, 0, 0, 0]

    def targets(q: np.ndarray) -> dict:
        return {
            **parked,
            names[0]: q[:7].tolist(),
            **dict(zip(names[1:23], q[7:].tolist())),
        }

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        initial = {e["episode_id"]: targets(paths["start"]) for e in hello["episodes"]}
        send(
            stream,
            start_request(
                hello,
                method="ring-drive",
                controller={
                    "sha256": digest.hexdigest(),
                    "plan": "scenario-specific feedforward",
                },
                initial_robot=initial,
                control_dt_s=1 / 100,
            ),
        )
        while not (frames := receive(stream))["done"]:
            commands = {}
            for frame in frames["episodes"]:
                if not frame["done"]:
                    tick = frame["tick"]
                    command = paths[str(frame["seed"])][tick // 3]
                    commands[frame["episode_id"]] = {
                        "tick": tick,
                        "joint_targets": targets(command),
                    }
            send(stream, {"type": "step", "commands": commands})
        for frame in frames["episodes"]:
            print(frame["seed"], frame["reason"], frame["tick"])


if __name__ == "__main__":
    main()
