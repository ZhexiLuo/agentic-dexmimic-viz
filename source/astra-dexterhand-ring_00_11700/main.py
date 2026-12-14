import argparse
import hashlib
import socket
from pathlib import Path

import numpy as np
from control import Controller
from grasp import load
from h2r_io.client import receive, send, start_request


def targets(names, left):
    values = [
        left[:7].tolist(),
        *left[7:].tolist(),
        [0.55, 0.35, 1.0, 1.0, 0.0, 0.0, 0.0],
        *([0.0] * 22),
    ]
    return dict(zip(names, values))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    scene = load(args.task)
    here = Path(__file__).parent
    grasp = np.load(here / "grasp.npy")
    digest = hashlib.sha256(
        b"".join(
            (here / file).read_bytes()
            for file in ["grasp.py", "grasp.npy", "control.py", "main.py"]
        )
    ).hexdigest()
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        agents = {e["episode_id"]: Controller(*scene, grasp) for e in hello["episodes"]}
        initial = {k: targets(names, c.initial) for k, c in agents.items()}
        send(
            stream,
            start_request(
                hello,
                method="ring-walk",
                controller={"sha256": digest},
                initial_robot=initial,
                control_dt_s=0.01,
                bodies=["object_ring"],
            ),
        )
        while not (frames := receive(stream))["done"]:
            commands = {}
            for e in frames["episodes"]:
                if e["done"]:
                    continue
                k = e["episode_id"]
                left = agents[k].act(
                    e["tick"],
                    np.array(e["robot_q"]),
                    np.array(e["bodies"]["object_ring"]),
                )
                commands[k] = {"tick": e["tick"], "joint_targets": targets(names, left)}
            send(stream, {"type": "step", "commands": commands})
        for e in frames["episodes"]:
            print(e["seed"], e["tick"], e["reason"])


if __name__ == "__main__":
    main()
