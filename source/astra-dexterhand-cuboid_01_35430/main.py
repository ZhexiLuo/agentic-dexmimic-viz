import argparse
import hashlib
import socket
import sys
from pathlib import Path

import h2r_io
import numpy as np
from h2r_io.client import receive, send, start_request
from pipe_io import Pipe
from plan import trajectory
from scipy.spatial.transform import Rotation as R


def named(names, position, rotation, fingers):
    left = [*position, *rotation.as_quat(scalar_first=True)]
    right = [0.55, 0.4, 1.35, 1.0, 0.0, 0.0, 0.0]
    return dict(zip(names, [left, *fingers, right, *([0.0] * 22)]))


def serve(stream, task):
    hello = receive(stream)
    names = hello["joint_names"]
    p, r, target, aim, fingers, offset, grip, init = trajectory(task)
    pos, q = task.demo.part_pose("cuboid")
    start = R.from_quat(q[0], scalar_first=True)
    initial = named(names, pos[0] + start.apply(offset[0]), start * grip[0], init)
    poses = {e["episode_id"]: initial for e in hello["episodes"]}
    source = Path(__file__).parent
    digest = hashlib.sha256(
        b"".join((source / f).read_bytes() for f in ("plan.py", "main.py", "poses.npy"))
    )
    send(
        stream,
        start_request(
            hello,
            method="pinch",
            controller={"sha256": digest.hexdigest()},
            initial_robot=poses,
            control_dt_s=1 / 30,
            bodies=["object_cuboid"],
        ),
    )
    feedback = {key: np.zeros(6) for key in poses}
    while True:
        frames = receive(stream)
        if frames["done"]:
            break
        commands = {}
        for frame in frames["episodes"]:
            if frame["done"]:
                continue
            key = frame["episode_id"]
            i = round(frame["time_s"] * 30)
            obj = np.asarray(frame["bodies"]["object_cuboid"])
            delta = (r[i] * R.from_quat(obj[3:7], scalar_first=True).inv()).as_rotvec()
            correction = feedback[key]
            correction[:] = 0.78 * correction + 0.22 * np.r_[p[i] - obj[:3], delta]
            rot = R.from_rotvec(0.8 * correction[3:])
            lever = r[i].apply(offset[i])
            xyz = target[i] + 0.6 * correction[:3] + rot.apply(lever) - lever
            action = named(names, xyz, rot * aim[i], fingers[i])
            commands[key] = {"tick": frame["tick"], "joint_targets": action}
        send(stream, {"type": "step", "commands": commands})
    for f in frames["episodes"]:
        print(f["seed"], f["reason"], f["tick"], file=sys.stderr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--socket")
    parser.add_argument("--pipe", action="store_true")
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    if args.pipe:
        serve(Pipe(sys.stdin.buffer, sys.stdout.buffer), task)
    else:
        with socket.socket(socket.AF_UNIX) as stream:
            stream.connect(args.socket)
            serve(stream, task)


if __name__ == "__main__":
    main()
