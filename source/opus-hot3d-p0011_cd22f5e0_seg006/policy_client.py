"""h2r-bench socket client for the object-aware retargeting controller.

Connects to an `h2r-bench evaluate-server` socket, proposes the retargeted initial pose and, at every
30 Hz control tick, sends wrist pose and finger targets from `controller.ObjectAwareController`
using the observed object body pose and the observed wrist poses.
"""

import argparse
import hashlib
import json
import socket
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import h2r_io  # noqa: E402
from controller import ObjectAwareController, Reference  # noqa: E402
from kinematics import HandModel  # noqa: E402
from plan import Plan  # noqa: E402

PROTOCOL = "h2r-evaluation-v2"
DEFAULT_OPTIONS = {"feedforward": True, "ff_delay": 0.01, "keypoint_budget_m": 0.03, "tip_budget_m": 0.02,
                   "smoothing": 0.2, "squeeze": {"left": 0.0, "right": 0.3}}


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


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(socket_path, task_path, plan_path, method, options=None):
    options = {**DEFAULT_OPTIONS, **(options or {})}
    task = h2r_io.load_task(task_path)
    arrays = np.load(plan_path)
    plan = Plan(arrays)
    hand = HandModel(task.scene_xml)
    reference = Reference(task, arrays)
    record = {"name": "object-aware-retarget", "plan": Path(plan_path).name, "plan_sha256": sha256(plan_path),
              "controller_sha256": sha256(HERE / "controller.py"), "options": options}

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(socket_path)
        hello = receive(stream)
        if hello.get("protocol") != PROTOCOL:
            raise RuntimeError(f"Unsupported protocol: {hello.get('protocol')}")
        names = list(hello["joint_names"])
        columns, column = {}, 0
        for name, control in zip(names, hello["joint_controls"]):
            width = 7 if control == "pose" else 1
            columns[name] = (column, column + width)
            column += width
        object_body = task.object_binding["roots"]["target"]["body"]
        controllers = {e["episode_id"]: ObjectAwareController(hand, reference, plan, **options)
                       for e in hello["episodes"]}

        def joint_targets(wrists, fingers):
            targets = {}
            for side in ("left", "right"):
                targets[f"{side}_wrist_joint"] = [float(x) for x in wrists[side]]
                for name, value in zip(plan.joint_names[side], fingers[side]):
                    targets[name] = float(value)
            missing = set(names) - set(targets)
            if missing:
                raise RuntimeError(f"targets miss joints {sorted(missing)}")
            return targets

        first = next(iter(controllers.values()))
        initial = joint_targets({s: plan.sample_wrist(s, 0.0) for s in ("left", "right")},
                                {s: first.fingers(s, 0.0) for s in ("left", "right")})
        send(stream, {
            "type": "start", "task_id": hello["task_id"],
            "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": method,
                        "controller": record},
            "requirements": {"bodies": [object_body], "contacts": False, "control_dt_s": 1.0 / 30.0},
            "initial_robot": {e["episode_id"]: initial for e in hello["episodes"]},
        })
        frames = receive(stream)
        while not frames["done"]:
            commands = {}
            for frame in frames["episodes"]:
                if frame["done"]:
                    continue
                q = frame["robot_q"]
                observed_wrists = {side: np.asarray(q[slice(*columns[f"{side}_wrist_joint"])], dtype=float)
                                   for side in ("left", "right")}
                body = frame["bodies"].get(object_body)
                observed_object = None if body is None else np.asarray(body[:7], dtype=float)
                wrists, fingers = controllers[frame["episode_id"]].targets(frame["time_s"], observed_object,
                                                                          observed_wrists)
                commands[frame["episode_id"]] = {"tick": frame["tick"], "joint_targets": joint_targets(wrists, fingers)}
            send(stream, {"type": "step", "commands": commands})
            frames = receive(stream)
        for frame in frames["episodes"]:
            print(f"episode {frame['episode_id']} (seed {frame['seed']}): {frame.get('reason')} at tick {frame['tick']}",
                  file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--socket", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--plan", default=str(HERE / "plan.npz"))
    parser.add_argument("--method", default="object-aware-retarget")
    parser.add_argument("--options", default="{}", help="JSON overrides of the controller options")
    args = parser.parse_args(argv)
    run(args.socket, args.task, args.plan, args.method, json.loads(args.options))


if __name__ == "__main__":
    main()
