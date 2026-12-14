"""h2r-bench controller: kinematic MANO-to-Sharpa-Wave retargeting with closed-loop wrist and finger tracking.

The process connects to the evaluation server over a local Unix socket, retargets the task's human-hand reference
onto the robot hands (see `retarget.py`), asks the bench for the task's own model and joint layout in `hello`, and
then streams joint targets at 30 Hz from `policy.py` until every episode has ended.

    python main.py --task /path/to/task --socket /tmp/h2r.sock --method sharpa-mano-ik-track
"""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import policy  # noqa: E402
import retarget  # noqa: E402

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


def source_digest():
    """Hash of the deployed controller sources, recorded in the binding."""
    digest = hashlib.sha256()
    for name in ("main.py", "retarget.py", "policy.py"):
        path = HERE / name
        if path.is_file():
            digest.update(path.read_bytes())
    return digest.hexdigest()


def hand_layout(task):
    """Finger joint names per side, in the plan's column order, and the pose joint of each hand."""
    semantics = task.robot.semantics
    hands = {}
    for side in task.hand_sides:
        hands[side] = [f"{side}_{name}" for name in retarget.FINGER_JOINTS]
        if semantics["hands"][side]["arm"]["joints"][0] != f"{side}_wrist_joint":
            raise RuntimeError(f"Unexpected arm joint for the {side} hand")
    return hands


def joint_limits(task, model):
    """Target range of every scalar robot joint, from the task model."""
    limits = {}
    for side in task.hand_sides:
        for name in retarget.FINGER_JOINTS:
            joint = model.joint(f"{side}_{name}")
            limits[f"{side}_{name}"] = (float(joint.range[0]), float(joint.range[1]))
    return limits


STATE_WIDTH = {"pose": 7, "position": 1, "velocity": 1}


def split_state(hello, robot_q):
    """A pose joint takes seven columns of `robot_q`; every other joint takes one."""
    observed = {}
    offset = 0
    for name, control in zip(hello["joint_names"], hello["joint_controls"]):
        width = STATE_WIDTH[control]
        observed[name] = (float(robot_q[offset]) if width == 1
                          else np.asarray(robot_q[offset:offset + width], dtype=float))
        offset += width
    if offset != len(robot_q):
        raise RuntimeError(f"robot_q has {len(robot_q)} values, the joint layout {offset}")
    return observed


def initial_robot(hello, plan, joint_names):
    """The retargeted frame-0 pose, named per joint."""
    wanted = {}
    for side in plan.sides:
        wanted[f"{side}_wrist_joint"] = np.asarray(plan.wrist[side][0], dtype=float)
        for joint, value in zip(retarget.FINGER_JOINTS, plan.fingers[side][0]):
            wanted[f"{side}_{joint}"] = float(value)
    pose = {}
    for name in joint_names:
        if name not in wanted:
            raise RuntimeError(f"No retargeted value for joint {name}")
        value = wanted[name]
        pose[name] = value.tolist() if np.ndim(value) else float(value)
    return pose


def build(task_path, options):
    import h2r_io

    task = h2r_io.load_task(str(task_path))
    arrays = retarget.build_plan(task, **options)
    return task, policy.Plan(arrays, arrays["sides"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", required=True, help="Task package directory (read-only)")
    parser.add_argument("--socket", required=True)
    parser.add_argument("--method", default="sharpa-mano-ik-track")
    parser.add_argument("--position-gain", type=float, default=0.5)
    parser.add_argument("--rotation-gain", type=float, default=0.5)
    parser.add_argument("--finger-gain", type=float, default=0.4)
    parser.add_argument("--grasp-penetration-mm", type=float, default=1.5)
    parser.add_argument("--static-clearance-mm", type=float, default=4.0)
    parser.add_argument("--tip-weight", type=float, default=1.5)
    parser.add_argument("--clearance-mm", type=float, default=6.0)
    parser.add_argument("--object-gain", type=float, default=0.0,
                        help="Pull of the holding hand onto the manipulated object's reference (0 disables)")
    parser.add_argument("--object-rotation-gain", type=float, default=0.0,
                        help="Rotation of the holding hand onto the manipulated object's reference (0 disables)")
    parser.add_argument("--max-object-correction-mm", type=float, default=30.0)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    started = time.time()
    options = {"tip_weight": args.tip_weight, "table_clearance_m": args.clearance_mm / 1000.0,
               "grasp_penetration_m": args.grasp_penetration_mm / 1000.0,
               "static_clearance_m": args.static_clearance_mm / 1000.0}
    task, plan = build(args.task, options)
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    hands = hand_layout(task)
    limits = joint_limits(task, model)
    servos = {side: task.robot.semantics["pose_servos"][f"{side}_wrist_joint"] for side in task.hand_sides}
    if not args.quiet:
        print(f"[controller] plan ready in {time.time() - started:.1f}s: {plan.frames} frames for {plan.sides}",
              flush=True)

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        if hello.get("protocol") != PROTOCOL:
            raise RuntimeError(f"Unsupported protocol: {hello.get('protocol')}")
        controls = dict(zip(hello["joint_names"], hello["joint_controls"]))
        hands = {side: [name for name in hands[side]] for side in plan.sides}
        tracker = policy.Tracker(plan, hello["joint_names"], hands, servo=servos, limits=limits,
                                 position_gain=args.position_gain, rotation_gain=args.rotation_gain,
                                 finger_gain=args.finger_gain, object_gain=args.object_gain,
                                 object_rotation_gain=args.object_rotation_gain,
                                 max_object_correction=args.max_object_correction_mm / 1000.0,
                                 held_side=plan.held_side)
        roots = (hello.get("object") or {}).get("roots") or {}
        readable = set((hello.get("observation") or {}).get("bodies") or ())
        watched = {f"object_{name}": roots[name]["body"] for name in plan.objects
                   if name in roots and roots[name]["body"] in readable}
        pose = initial_robot(hello, plan, hello["joint_names"])
        for name, control in controls.items():
            if control == "velocity":
                pose[name] = 0.0
        send(stream, {
            "type": "start", "task_id": hello["task_id"],
            "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": args.method,
                        "controller": {"name": "release/main.py", "sha256": source_digest(),
                                       "checkpoint": "kinematic retargeting plan, no learned parameters",
                                       "options": options}},
            "requirements": {"bodies": sorted(set(watched.values())), "contacts": False,
                             "control_dt_s": 1.0 / CONTROL_HZ},
            "initial_robot": {episode["episode_id"]: pose for episode in hello["episodes"]},
        })
        period = 1.0 / CONTROL_HZ
        frames = receive(stream)
        step = 0
        while not frames["done"]:
            commands = {}
            for episode in frames["episodes"]:
                if episode["done"]:
                    continue
                observed = split_state(hello, episode["robot_q"])
                seen = episode.get("bodies") or {}
                objects = {name: seen[body_name] for name, body_name in watched.items() if body_name in seen}
                targets = tracker.targets(episode["time_s"], observed, objects)
                commands[episode["episode_id"]] = {
                    "tick": episode["tick"],
                    "joint_targets": {name: (value.tolist() if np.ndim(value) else float(value))
                                      for name, value in targets.items()},
                }
            send(stream, {"type": "step", "commands": commands})
            frames = receive(stream)
            step += 1
        for episode in frames["episodes"]:
            print(f"episode {episode['episode_id']} (seed {episode['seed']}): {episode.get('reason')} "
                  f"at tick {episode['tick']}", flush=True)
        print(f"[controller] {step} control steps in {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
