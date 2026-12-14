"""h2r-bench controller: replays the precomputed grasp/wrist plan (plan.npz) over the evaluation socket.

    python main.py --socket /tmp/h2r_x.sock --method <name> [--plan plan.npz]
"""
import argparse
import hashlib
import json
import os
import socket
import struct

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROTOCOL = "h2r-evaluation-v2"
CONTROL_DT = 1.0 / 30.0


def send(stream, message):
    payload = json.dumps(message, allow_nan=False).encode()
    stream.sendall(struct.pack(">I", len(payload)) + payload)


def receive(stream):
    def read(n):
        buf = b""
        while len(buf) < n:
            chunk = stream.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("server closed the connection")
            buf += chunk
        return buf
    msg = json.loads(read(struct.unpack(">I", read(4))[0]))
    if msg.get("type") == "error":
        raise RuntimeError(msg["message"])
    return msg


def slerp_wxyz(q0, q1, a):
    q0 = np.asarray(q0, float)
    q1 = np.asarray(q1, float)
    if np.dot(q0, q1) < 0:
        q1 = -q1
    d = np.clip(np.dot(q0, q1), -1, 1)
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
    else:
        th = np.arccos(d)
        q = (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)
    return q / np.linalg.norm(q)


class Plan:
    def __init__(self, path, lead_s, squeeze):
        z = np.load(path)
        self.wp = z["wrist_pos"]
        self.wq = z["wrist_wxyz"]
        for i in range(1, len(self.wq)):          # hemisphere continuity
            if np.dot(self.wq[i], self.wq[i - 1]) < 0:
                self.wq[i] = -self.wq[i]
        self.fingers = dict(zip([str(n) for n in z["finger_joints"]], z["q_grasp"].astype(float)))
        self.squeeze = {str(k): float(v) for k, v in zip(z["squeeze_joints"], z["squeeze_delta"])} \
            if "squeeze_joints" in z else {}
        self.finger_traj = z["finger_traj"] if "finger_traj" in z else None
        self.lead = lead_s
        self.sq = squeeze
        self.n = len(self.wp)
        self.sha = hashlib.sha256(open(path, "rb").read()).hexdigest()

    def wrist(self, t):
        f = np.clip(t * 30.0, 0, self.n - 1)
        i = int(np.floor(f))
        j = min(i + 1, self.n - 1)
        a = f - i
        return (1 - a) * self.wp[i] + a * self.wp[j], slerp_wxyz(self.wq[i], self.wq[j], a)

    def finger_targets(self, t):
        out = dict(self.fingers)
        if self.finger_traj is not None:
            f = int(np.clip(round(t * 30.0), 0, self.n - 1))
            out = dict(zip(self.fingers.keys(), self.finger_traj[f]))
        ramp = min(1.0, t / 0.3)
        for k, v in self.squeeze.items():
            out[k] = out[k] + self.sq * ramp * v
        return out


def clamp(hello, targets):
    out = {}
    for name, rng, lim, ctl in zip(hello["joint_names"], hello["ctrl_range"], hello["ctrl_limited"],
                                   hello["joint_controls"]):
        v = targets[name]
        if ctl == "position" and lim:
            v = float(min(max(v, rng[0]), rng[1]))
        out[name] = v
    return out


def build_targets(hello, plan, t, parked):
    pos, q = plan.wrist(t + plan.lead)
    tg = dict(parked)
    tg.update(plan.finger_targets(t))
    tg["left_wrist_joint"] = [float(x) for x in pos] + [float(x) for x in q]
    return clamp(hello, tg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    ap.add_argument("--method", default="pinch-wrist-opt")
    ap.add_argument("--plan", default=os.path.join(HERE, "plan.npz"))
    ap.add_argument("--lead-s", type=float, default=0.06)
    ap.add_argument("--squeeze", type=float, default=1.0)
    args = ap.parse_args()
    plan = Plan(args.plan, args.lead_s, args.squeeze)
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        assert hello["protocol"] == PROTOCOL, hello.get("protocol")
        # Unused right hand: parked far from the plate, fingers open.
        p0, _ = plan.wrist(0.0)
        parked = {}
        for name, ctl in zip(hello["joint_names"], hello["joint_controls"]):
            parked[name] = 0.0
        parked["right_wrist_joint"] = [float(p0[0]), float(p0[1] + 0.45), float(p0[2] + 0.1), 1.0, 0.0, 0.0, 0.0]
        init = build_targets(hello, plan, 0.0, parked)
        init_noload = dict(init)
        send(stream, {
            "type": "start", "task_id": hello["task_id"],
            "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": args.method,
                        "controller": {"name": "pinch-wrist-opt/main.py", "plan_sha256": plan.sha,
                                       "lead_s": args.lead_s, "squeeze": args.squeeze}},
            "requirements": {"bodies": [], "contacts": False, "control_dt_s": CONTROL_DT},
            "initial_robot": {e["episode_id"]: init_noload for e in hello["episodes"]},
        })
        frames = receive(stream)
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                cmds[f["episode_id"]] = {"tick": f["tick"],
                                         "joint_targets": build_targets(hello, plan, f["time_s"], parked)}
            send(stream, {"type": "step", "commands": cmds})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} tick {f['tick']}")


if __name__ == "__main__":
    main()
