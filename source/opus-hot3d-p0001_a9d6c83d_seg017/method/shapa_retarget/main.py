"""h2r-bench controller for the vw_free_sharpa_wave hands: replays an offline keypoint-IK + grasp-closure plan.

The plan (`prepare_plan.py`, offline) holds per participating hand, at 30 Hz, the wrist world pose and the 22 finger
joint angles. Online, the controller evaluates the plan at the physics time with servo feed-forward and sends pose
targets for the free wrists plus position targets for the fingers.

    python main.py --socket /tmp/h2r.sock --method keypoint-ik-closure
"""

import argparse
import hashlib
import json
import pickle
import socket
import struct
import sys
from pathlib import Path

import numpy as np

PROTOCOL = "h2r-evaluation-v2"
CONTROL_HZ = 150.0
DEFAULT_DATA = Path(__file__).resolve().parent / "data"
WIDTHS = {"pose_wxyz": (7, 6)}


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


def joint_layout(names, units):
    layout, q = {}, 0
    for name, unit in zip(names, units):
        width = WIDTHS.get(unit, (1, 1))[0]
        layout[name] = slice(q, q + width)
        q += width
    return layout


class PlanReplay:
    def __init__(self, data_dir, demo_time_s, sides, ki=0.0):
        from shapa_retarget.plan import HandPlan
        from shapa_retarget.controller import Controller

        servo = json.loads((Path(data_dir) / "servo.json").read_text())
        plans = {}
        for side in sides:
            with open(Path(data_dir) / f"plan_{side}.pkl", "rb") as handle:
                ik = pickle.load(handle)
            plans[side] = HandPlan(demo_time_s, ik["pos"], ik["quat"], ik["fingers"], servo[f"{side}_wrist_joint"],
                                        finger_names=ik["finger_joints"])
        self.controller = Controller(plans, ki=ki)
        self.plans = plans
        self.sides = list(sides)

    def initial(self):
        return self.controller.initial()

    def step(self, t, dt, observed, object_pose=None):
        return self.controller.step(t, dt, observed, object_pose)


class ObjectPlan:
    """30 Hz reference of the scored object, for the object-feedback term."""

    def __init__(self, data_dir):
        with open(Path(data_dir) / "object_plan.pkl", "rb") as handle:
            data = pickle.load(handle)
        self.time_s, self.pos, self.quat = data["time_s"], data["pos"], data["quat"]

    def __call__(self, t):
        i = int(np.clip(np.searchsorted(self.time_s, t), 0, len(self.time_s) - 1))
        return self.pos[i], self.quat[i]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--socket", required=True)
    parser.add_argument("--method", default="keypoint-ik-closure")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--object-feedback", type=float, default=0.0)
    args = parser.parse_args()

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        if hello.get("protocol") != PROTOCOL:
            raise RuntimeError(f"Unsupported protocol: {hello.get('protocol')}")
        sides, names = hello["hand_sides"], hello["joint_names"]
        controls = dict(zip(names, hello["joint_controls"]))
        layout = joint_layout(names, hello["joint_units"])
        end_tick, dt = hello["end_tick"], hello["dt_s"]
        demo_time_s = np.arange(int(round(end_tick * dt * 30)) + 1) / 30.0
        replay = PlanReplay(args.data, demo_time_s, sides, ki=args.object_feedback)
        initial = replay.initial()

        def targets_for(side, x, quat, fingers):
            out = {f"{side}_wrist_joint": [float(v) for v in x] + [float(v) for v in quat]}
            for name, value in zip(replay.plans[side].finger_names, fingers):
                out[name] = float(value)
            return out

        def rest_pose():
            pose = {}
            for name, bounds, limited in zip(names, hello["ctrl_range"], hello["ctrl_limited"]):
                if controls[name] == "velocity":
                    pose[name] = 0.0
                elif controls[name] == "pose" or bounds is None:
                    pose[name] = [0.0, 0.6, 1.3, 1.0, 0.0, 0.0, 0.0]
                else:
                    pose[name] = float(min(max(0.0, bounds[0]), bounds[1]) if limited else 0.0)
            return pose

        initial_robot = {}
        for episode in hello["episodes"]:
            pose = rest_pose()
            for side in sides:
                x, quat, fingers = initial[side]
                pose.update(targets_for(side, x, quat, fingers))
            initial_robot[episode["episode_id"]] = {n: (v if controls[n] == "pose" else float(v)) for n, v in pose.items()}

        send(stream, {
            "type": "start", "task_id": hello["task_id"],
            "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": args.method,
                        "controller": {"name": "keypoint-ik-closure", "sha256": _plan_digest(Path(args.data))}},
            "requirements": {"bodies": ["object_target"], "contacts": False, "control_dt_s": 1 / CONTROL_HZ},
            "initial_robot": initial_robot,
        })
        frames = receive(stream)
        last_tick = {e["episode_id"]: None for e in hello["episodes"]}
        while not frames["done"]:
            commands = {}
            for frame in frames["episodes"]:
                if frame["done"]:
                    continue
                tick = frame["tick"]
                t = tick * dt
                prev = last_tick[frame["episode_id"]]
                step_dt = dt if prev is None else max(1e-4, (tick - prev) * dt)
                last_tick[frame["episode_id"]] = tick
                robot_q = np.asarray(frame["robot_q"], float)
                observed = {side: (robot_q[layout[f"{side}_wrist_joint"]][:3],
                                   robot_q[layout[f"{side}_wrist_joint"]][3:]) for side in sides}
                body = (frame.get("bodies") or {}).get("object_target")
                object_pose = None
                if body is not None:
                    body = np.asarray(body, float)
                    object_pose = (body[:3], body[3:7] / max(np.linalg.norm(body[3:7]), 1e-9))
                command = replay.step(t, step_dt, observed, object_pose)
                targets = {n: (v if controls[n] == "pose" else float(v)) for n, v in rest_pose().items()}
                for side in sides:
                    x, quat, fingers = command[side]
                    targets.update(targets_for(side, x, quat, fingers))
                commands[frame["episode_id"]] = {"tick": tick, "joint_targets": targets}
            send(stream, {"type": "step", "commands": commands})
            frames = receive(stream)
        for frame in frames["episodes"]:
            print(f"episode {frame['episode_id']} (seed {frame['seed']}): {frame.get('reason')} at tick {frame['tick']}")


def _plan_digest(directory):
    digest = hashlib.sha256()
    for path in sorted(Path(directory).glob("*.pkl")):
        digest.update(path.read_bytes())
    return digest.hexdigest()


if __name__ == "__main__":
    sys.exit(main())
