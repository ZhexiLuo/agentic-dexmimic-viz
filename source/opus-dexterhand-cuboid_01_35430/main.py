"""h2r-bench controller: plays a retargeted hand plan with grasp tightening and closed-loop object correction.

Usage: python main.py --socket /tmp/x.sock --method <name> [--plan plan.npz]
"""
import argparse
import hashlib
import json
import socket
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
PROTOCOL = "h2r-evaluation-v2"


def send(stream, message):
    payload = json.dumps(message, allow_nan=False).encode()
    stream.sendall(struct.pack(">I", len(payload)) + payload)


def receive(stream):
    def read(count):
        data = b""
        while len(data) < count:
            chunk = stream.recv(count - len(data))
            if not chunk:
                raise ConnectionError("server closed")
            data += chunk
        return data
    message = json.loads(read(struct.unpack(">I", read(4))[0]))
    if message.get("type") == "error":
        raise RuntimeError(message["message"])
    return message


class Plan:
    def __init__(self, path, cfg):
        z = np.load(path, allow_pickle=True)
        self.t = z["time_s"]
        self.pos = z["wrist_pos"]
        self.quat = z["wrist_quat"]
        self.fingers = z["fingers"]
        self.names = [str(n) for n in z["finger_names"]]
        self.obj = z["obj_pose"] if "obj_pose" in z else None
        self.cfg = cfg
        self.rots = R.from_quat(self.quat, scalar_first=True)

    def at(self, t):
        t = float(np.clip(t, self.t[0], self.t[-1]))
        i = min(int(np.searchsorted(self.t, t, side="right")) - 1, len(self.t) - 2)
        a = (t - self.t[i]) / (self.t[i + 1] - self.t[i])
        pos = (1 - a) * self.pos[i] + a * self.pos[i + 1]
        r0, r1 = self.rots[i], self.rots[i + 1]
        rot = r0 * R.from_rotvec(a * (r0.inv() * r1).as_rotvec())
        f = (1 - a) * self.fingers[i] + a * self.fingers[i + 1]
        obj = None
        if self.obj is not None:
            op = (1 - a) * self.obj[i, :3] + a * self.obj[i + 1, :3]
            o0 = R.from_quat(self.obj[i, 3:], scalar_first=True)
            o1 = R.from_quat(self.obj[i + 1, 3:], scalar_first=True)
            obj = (op, o0 * R.from_rotvec(a * (o0.inv() * o1).as_rotvec()))
        return pos, rot, f, obj


def build_targets(hello, plan, t, extra=None, wrist_override=None):
    pos, rot, f, _ = plan.at(t)
    if wrist_override is not None:
        pos, rot = wrist_override
    fingers = dict(zip(plan.names, f))
    if extra:
        for k, v in extra.items():
            fingers[k] = fingers.get(k, 0.0) + v
    targets = {}
    for name, rng, lim, ctl in zip(hello["joint_names"], hello["ctrl_range"], hello["ctrl_limited"],
                                   hello["joint_controls"]):
        if name == "left_wrist_joint":
            q = rot.as_quat(scalar_first=True)
            targets[name] = [*map(float, pos), *map(float, q)]
        elif name == "right_wrist_joint":
            targets[name] = [0.1, 0.45, 1.35, 1.0, 0.0, 0.0, 0.0]
        elif name in fingers:
            v = fingers[name]
            targets[name] = float(np.clip(v, rng[0], rng[1]) if lim else v)
        else:
            targets[name] = float(min(max(0.0, rng[0]), rng[1]) if lim else 0.0)
    return targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    ap.add_argument("--method", default="ik-retarget-objservo")
    ap.add_argument("--plan", default=str(HERE / "plan.npz"))
    ap.add_argument("--config", default=str(HERE / "config.json"))
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text()) if Path(a.config).is_file() else {}
    plan = Plan(a.plan, cfg)
    sha = hashlib.sha256(Path(a.plan).read_bytes() + json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    from controller import Controller
    with socket.socket(socket.AF_UNIX) as s:
        s.connect(a.socket)
        hello = receive(s)
        if a.log:
            Path(a.log).write_text(json.dumps(hello, indent=1))
        ctrl_dt = hello["dt_s"] * int(cfg.get("control_ticks", 10))
        bodies = ["object_cuboid"] if "object_cuboid" in hello["observation"]["bodies"] else []
        ctrls = {e["episode_id"]: Controller(hello, plan, cfg) for e in hello["episodes"]}
        init = build_targets(hello, plan, 0.0, extra=cfg.get("init_extra"))
        send(s, {"type": "start", "task_id": hello["task_id"],
                 "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": a.method,
                             "controller": {"name": "main.py", "plan_sha256": sha}},
                 "requirements": {"bodies": bodies, "contacts": False, "control_dt_s": ctrl_dt},
                 "initial_robot": {e["episode_id"]: init for e in hello["episodes"]}})
        frames = receive(s)
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                cmds[f["episode_id"]] = {"tick": f["tick"], "joint_targets": ctrls[f["episode_id"]].step(f, ctrl_dt)}
            send(s, {"type": "step", "commands": cmds})
            frames = receive(s)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} tick {f['tick']}", file=sys.stderr)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
