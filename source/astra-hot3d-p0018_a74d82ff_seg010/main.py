import argparse
import hashlib
import socket

import h2r_io
import numpy as np
from feedback import Tracker
from h2r_io.client import receive, send, start_request
from motion import plan


def named(names, targets):
    return dict(
        zip(
            names,
            [a for pose in targets for a in [pose[:7].tolist(), *pose[7:].tolist()]],
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    q, v, targets = plan(task)
    digest = hashlib.sha256(targets.tobytes()).hexdigest()
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        start = named(names, q[0, 7:].reshape(2, 29))
        states = {ep["episode_id"]: Tracker(q, v, targets) for ep in hello["episodes"]}
        initial = {ep["episode_id"]: start for ep in hello["episodes"]}
        send(
            stream,
            start_request(
                hello,
                method="relay",
                controller={"plan_sha256": digest},
                initial_robot=initial,
                control_dt_s=hello["dt_s"],
                bodies=["object_target"],
            ),
        )
        while True:
            frames = receive(stream)
            if frames["done"]:
                for f in frames["episodes"]:
                    print(f["seed"], f["tick"], f["reason"], f.get("detail"))
                break
            commands = {}
            for f in frames["episodes"]:
                if not f["done"]:
                    tick = f["tick"]
                    target = states[f["episode_id"]].step(
                        tick,
                        np.array(f["robot_q"]),
                        np.array(f["robot_dq"]),
                        np.array(f["bodies"]["object_target"]),
                    )
                    command = named(names, target)
                    commands[f["episode_id"]] = {"tick": tick, "joint_targets": command}
            send(stream, {"type": "step", "commands": commands})


if __name__ == "__main__":
    main()
