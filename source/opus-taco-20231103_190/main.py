"""h2r-bench controller: penetration-aware kinematic retargeting with a contact band and closed-loop servo feedback.

Builds the whole plan from the task's demo at startup (no learning, no neural network), then streams joint targets
over the evaluation socket at 30 Hz, adding proportional feedback on the measured robot state so the servo's
tracking lag and contact load do not build up.

    python main.py --socket /tmp/h2r.sock --task /path/to/task/vw_free_sharpa_wave --method contact-band-ik
"""

import argparse
import hashlib
import json
import os
import socket
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import h2r_io  # noqa: E402
import mujoco  # noqa: E402
from ik import IkConfig  # noqa: E402
from planner3 import build_plan  # noqa: E402

PROTOCOL = "h2r-evaluation-v2"
CONTROL_HZ = 30.0

# Per-side contact band (metres, signed distance of the fingertip pad to the object surface).
# The demo's MANO fingertips sit 1-3 cm inside the object, so the pads are held at the surface instead; a hand only
# presses (negative depth) once its object starts to move in the reference.
PARAMS = {
    "per_side": {
        "left": {"depth_min": 0.002, "depth_max": 0.004, "depth_out": 0.004, "shaft_out": 0.003},
        "right": {"depth_min": -0.004, "depth_max": -0.001, "depth_out": 0.003, "shaft_out": 0.002},
    },
}
POSE_GAIN = 0.0     # proportional gain on the measured wrist pose error
FINGER_GAIN = 0.0   # proportional gain on the measured finger-joint error


def send(stream, message):
    payload = json.dumps(message, allow_nan=False).encode()
    stream.sendall(struct.pack(">I", len(payload)) + payload)


def receive(stream):
    def read(count):
        data = b""
        while len(data) < count:
            chunk = stream.recv(count - len(data))
            if not chunk:
                raise ConnectionError("evaluation server closed the connection")
            data += chunk
        return data
    message = json.loads(read(struct.unpack(">I", read(4))[0]))
    if message.get("type") == "error":
        raise RuntimeError(f"server rejected the request: {message['message']}")
    return message


def artifact_record(plan, task_path):
    """Hash the deployed artifact: the controller source plus the derived plan, for the run's binding."""
    digest = hashlib.sha256()
    for name in sorted(os.listdir(HERE)):
        if name.endswith(".py") or name == "params.json":
            digest.update(open(os.path.join(HERE, name), "rb").read())
    for side in sorted(plan.X):
        digest.update(np.ascontiguousarray(plan.X[side], dtype=np.float64).tobytes())
    return {"name": "contact-band-ik", "checkpoint": os.path.abspath(__file__),
            "sha256": digest.hexdigest(), "task": task_path, "control_hz": CONTROL_HZ}


def quat_error(q_target, q_actual):
    """Rotation vector of q_actual^-1 * q_target (world-frame shortest arc)."""
    w1, x1, y1, z1 = q_target
    w2, x2, y2, z2 = q_actual
    # inverse of the actual
    wi, xi, yi, zi = w2, -x2, -y2, -z2
    r = np.array([wi * w1 - xi * x1 - yi * y1 - zi * z1, wi * x1 + xi * w1 + yi * z1 - zi * y1,
                  wi * y1 - xi * z1 + yi * w1 + zi * x1, wi * z1 + xi * y1 - yi * x1 + zi * w1])
    if r[0] < 0:
        r = -r
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, r, 1.0)
    return v


def command(plan, time_s, episode, controls, names, layout):
    """Plan target at this time, corrected by proportional feedback on the measured robot state."""
    base = plan.targets(time_s)
    q = np.asarray(episode["robot_q"], float)
    out = {name: 0.0 for name in names if controls[name] == "velocity"}
    for side, hand in plan.hands.items():
        joint = f"{side}_wrist_joint"
        measured = q[layout[joint][0]]
        target = base[side][:7].copy()
        target[3:7] /= np.linalg.norm(target[3:7])
        cmd_p, cmd_q = target[:3], target[3:7].copy()
        if POSE_GAIN > 0 and np.all(np.isfinite(measured)):
            cmd_p = target[:3] + POSE_GAIN * (target[:3] - measured[:3])
            v = quat_error(target[3:7], measured[3:7] / np.linalg.norm(measured[3:7]))
            mujoco.mju_quatIntegrate(cmd_q, POSE_GAIN * v, 1.0)
            cmd_q /= np.linalg.norm(cmd_q)
        out[joint] = [float(x) for x in np.r_[cmd_p, cmd_q]]
        for i, name in enumerate(hand.finger_names):
            value = base[side][7 + i]
            measured_v = q[layout[name][0]][0]
            if FINGER_GAIN > 0 and np.isfinite(measured_v):
                value = value + FINGER_GAIN * (value - measured_v)
            out[name] = float(np.clip(value, hand.lo[i], hand.hi[i]))
    # The other hand (if any, for a single-hand task) holds its initial pose.
    for name in names:
        if name not in out:
            out[name] = plan.hold[name]
    return out


def main():
    global POSE_GAIN, FINGER_GAIN
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--socket", required=True)
    parser.add_argument("--task", required=True, help="task package directory")
    parser.add_argument("--method", default="contact-band-ik")
    parser.add_argument("--pose-gain", type=float, default=POSE_GAIN)
    parser.add_argument("--finger-gain", type=float, default=FINGER_GAIN)
    parser.add_argument("--params", default=None,
                        help="IK/grasp parameters as JSON; default: params.json next to this file, else PARAMS")
    args = parser.parse_args()
    POSE_GAIN, FINGER_GAIN = args.pose_gain, args.finger_gain

    task = h2r_io.load_task(args.task)
    if args.params is not None:
        params = json.loads(args.params)
    elif os.path.isfile(os.path.join(HERE, "params.json")):
        params = json.load(open(os.path.join(HERE, "params.json")))
    else:
        params = json.loads(json.dumps(PARAMS))
    if "per_side" in params:
        params["per_side"] = {k: dict(v) for k, v in params["per_side"].items()}
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    squeeze = params.pop("squeeze_rad", None)
    plan = build_plan(task, model, IkConfig(**params), squeeze_rad=squeeze)
    record = artifact_record(plan, os.path.abspath(args.task))
    print(f"plan built: {len(plan.time)} frames, sha256 {record['sha256'][:16]}", flush=True)

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        if hello.get("protocol") != PROTOCOL:
            raise RuntimeError(f"unsupported protocol: {hello.get('protocol')}")
        names = hello["joint_names"]
        controls = dict(zip(names, hello["joint_controls"]))
        layout = h2r_io.joint_layout(task.robot.semantics)
        pose = {}
        for side in task.hand_sides:
            values = plan.initial()[side]
            pose[f"{side}_wrist_joint"] = [float(x) for x in values[:7]]
            for joint, value in zip(plan.hands[side].finger_names, values[7:]):
                pose[joint] = float(value)
        for name, bounds, limited in zip(names, hello["ctrl_range"], hello["ctrl_limited"]):
            if name not in pose:   # joints of a hand the task does not use
                pose[name] = min(max(0.0, bounds[0]), bounds[1]) if limited else 0.0
        plan.hold = pose
        initial = {episode["episode_id"]: pose for episode in hello["episodes"]}
        send(stream, {
            "type": "start", "task_id": hello["task_id"],
            "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"],
                        "method": args.method, "controller": record},
            "requirements": {"bodies": [], "contacts": False, "control_dt_s": 1.0 / CONTROL_HZ},
            "initial_robot": initial,
        })
        frames = receive(stream)
        while not frames["done"]:
            commands = {}
            for episode in frames["episodes"]:
                if episode["done"]:
                    continue
                commands[episode["episode_id"]] = {
                    "tick": episode["tick"],
                    "joint_targets": command(plan, episode["time_s"], episode, controls, names, layout)}
            send(stream, {"type": "step", "commands": commands})
            frames = receive(stream)
        for episode in frames["episodes"]:
            print(f"episode {episode['episode_id']} (seed {episode['seed']}): "
                  f"{episode.get('reason')} at tick {episode['tick']}", flush=True)


if __name__ == "__main__":
    main()
