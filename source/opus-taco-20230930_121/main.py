"""Deployed controller: kinematic retargeting of the human demonstration, replayed in closed loop.

The method loads the task, solves the per-frame hand IK on the task's own robot model (see retarget.py and
plan.py), and then drives the evaluation's physics from a local Unix socket: each control period it sends the
reference wrist pose and finger angles of the current reference frame, with an optional lead and a pose error
correction measured from the observed wrist state (the pose servo of the free wrist has a finite bandwidth).

    python main.py --socket /tmp/h2r.sock --task /path/to/task --method ik-replay
"""

import argparse
import json
import os
import socket
import struct
import sys

import numpy as np
from scipy.spatial.transform import Rotation

PROTOCOL = "h2r-evaluation-v2"
CONTROL_HZ = 30.0


def send(stream, message):
    payload = json.dumps(message, allow_nan=False).encode()
    stream.sendall(struct.pack(">I", len(payload)) + payload)


def receive(stream):
    def read(count):
        data = b""
        while len(data) < count:
            chunk = stream.recv(count - len(data))
            if not chunk:
                raise ConnectionError("Evaluation server closed the connection")
            data += chunk
        return data

    message = json.loads(read(struct.unpack(">I", read(4))[0]))
    if message.get("type") == "error":
        raise RuntimeError(f"Server rejected the request: {message['message']}")
    return message


def quaternion_correction(target, actual):
    """Shortest-arc world rotation taking the observed wrist orientation to the target one."""
    error = Rotation.from_quat(target, scalar_first=True) * Rotation.from_quat(actual, scalar_first=True).inv()
    return error


def make_initial_pose(hello, plan, args):
    """Every joint of the first episode's initial state, by name."""
    pose = {}
    sides = plan["hands"]
    for name, bounds, limited, control in zip(hello["joint_names"], hello["ctrl_range"], hello["ctrl_limited"],
                                              hello["joint_controls"]):
        side = name.split("_")[0] if name.split("_")[0] in ("left", "right") else None
        if control == "pose" and side in sides:
            pose[name] = [float(v) for v in sides[side]["wrist"][0]]
            continue
        value = 0.0
        if side in sides and name in sides[side]["finger_joints"]:
            index = sides[side]["finger_joints"].index(name)
            value = float(sides[side]["finger_q"][0, index])
        if limited:
            value = float(min(max(value, bounds[0]), bounds[1]))
        pose[name] = value
    return pose


def joint_columns(hello):
    """Start column of every joint in robot_q: a pose joint takes seven columns, every other joint one."""
    columns, column = {}, 0
    for name, control in zip(hello["joint_names"], hello["joint_controls"]):
        columns[name] = column
        column += 7 if control == "pose" else 1
    return columns


def targets_for(frame, hello, plan, args, controls, stride, side_of, columns):
    """Joint targets for one episode at its current tick."""
    tick_index = frame["tick"] // stride
    last = len(plan["time_s"]) - 1
    index = min(tick_index, last)
    lead_index = min(tick_index + args.lead_frames, last)
    target = {}
    for name in hello["joint_names"]:
        side = side_of.get(name)
        if side is None:
            target[name] = 0.0
            continue
        hand = plan["hands"][side]
        if controls[name] == "pose":
            pose = hand["wrist"][lead_index].copy()
            if args.pose_gain > 0.0:
                i = columns[name]
                current = np.asarray(frame["robot_q"][i:i + 7], dtype=float)
                if np.all(np.isfinite(current)) and abs(np.linalg.norm(current[3:]) - 1.0) < 0.1:
                    pose[:3] += args.pose_gain * (hand["wrist"][index][:3] - current[:3])
                    pose[3:] = quaternion_correction(pose[3:], current[3:]).as_quat(scalar_first=True)
            pose[3:] /= np.linalg.norm(pose[3:])
            target[name] = [float(v) for v in pose]
        elif name in hand["finger_joints"]:
            target[name] = float(hand["finger_q"][index, hand["finger_joints"].index(name)])
        else:
            target[name] = 0.0
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--socket", required=True)
    parser.add_argument("--task", required=True, help="Task package directory the method was built for")
    parser.add_argument("--method", default="ik-replay")
    parser.add_argument("--lead-frames", type=int, default=0, help="Reference frames to run ahead of the clock")
    parser.add_argument("--pose-gain", type=float, default=0.0, help="Gain of the wrist pose error correction")
    parser.add_argument("--control-hz", type=float, default=CONTROL_HZ)
    parser.add_argument("--squeeze-plan", default="", help="Grasp bias segments start:stop:rad, comma separated")
    parser.add_argument("--squeeze-side", default="right")
    parser.add_argument("--wrist-plan", default="", help="npz with per-side wrist command overrides")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.task not in sys.path:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import h2r_io
    from plan import build_plan
    import hashlib

    task = h2r_io.load_task(args.task)
    segments = []
    for piece in filter(None, args.squeeze_plan.split(",")):
        a, b, value = piece.split(":")
        segments.append((int(a), int(b), float(value)))
    plan = build_plan(task, grasp={"side": args.squeeze_side, "segments": segments})
    if args.wrist_plan:
        overrides = np.load(args.wrist_plan)
        for side in plan["hands"]:
            key = f"wrist_{side}"
            if key in overrides.files:
                command = np.asarray(overrides[key], dtype=float)
                command[0] = plan["hands"][side]["wrist"][0]   # the initial state stays the retargeted first pose
                plan["hands"][side]["wrist"] = command
    sources = [os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
               for name in ("main.py", "plan.py", "retarget.py")]
    digest = hashlib.sha256()
    for path in sources:
        with open(path, "rb") as stream:
            digest.update(stream.read())
    controller = {"name": "ik-replay", "sha256": digest.hexdigest(), "sources": [os.path.basename(p)
                                                                                 for p in sources]}

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        if hello.get("protocol") != PROTOCOL:
            raise RuntimeError(f"Unsupported protocol: {hello.get('protocol')}")
        controls = dict(zip(hello["joint_names"], hello["joint_controls"]))
        side_of = {}
        for name in hello["joint_names"]:
            side = name.split("_")[0]
            if side in plan["hands"]:
                side_of[name] = side
        stride = max(1, int(round((1.0 / args.control_hz) / hello["dt_s"])))
        columns = joint_columns(hello)
        pose = make_initial_pose(hello, plan, args)
        send(stream, {
            "type": "start", "task_id": hello["task_id"],
            "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"],
                        "method": args.method, "controller": controller},
            "requirements": {"bodies": [], "contacts": False, "control_dt_s": stride * hello["dt_s"]},
            "initial_robot": {episode["episode_id"]: pose for episode in hello["episodes"]},
        })
        frames = receive(stream)
        while not frames["done"]:
            commands = {}
            for frame in frames["episodes"]:
                if frame["done"]:
                    continue
                commands[frame["episode_id"]] = {
                    "tick": frame["tick"],
                    "joint_targets": targets_for(frame, hello, plan, args, controls, stride, side_of, columns)}
            send(stream, {"type": "step", "commands": commands})
            frames = receive(stream)
        for frame in frames["episodes"]:
            print(f"episode {frame['episode_id']} (seed {frame['seed']}): {frame.get('reason')} "
                  f"at tick {frame['tick']}", flush=True)


if __name__ == "__main__":
    main()
