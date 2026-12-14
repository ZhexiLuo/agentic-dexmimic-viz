"""h2r-bench controller client: replays a keypoint-IK retargeting plan through the evaluation socket.

Pipeline: planner.build_plan (retarget.py keypoint IK per frame + pose-servo feedforward) -> PlanPlayer
(time-interpolated wrist pose / finger targets with small time leads) -> h2r-evaluation-v2 socket protocol.

    python main.py --socket /tmp/h2r_x.sock --task <task dir>
"""

import argparse
import hashlib
import json
import os
import socket
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

PROTOCOL = "h2r-evaluation-v2"


def send(stream, message):
    payload = json.dumps(message, allow_nan=False).encode()
    stream.sendall(struct.pack(">I", len(payload)) + payload)


def receive(stream):
    def read(n):
        data = b""
        while len(data) < n:
            chunk = stream.recv(n - len(data))
            if not chunk:
                raise ConnectionError("server closed")
            data += chunk
        return data
    msg = json.loads(read(struct.unpack(">I", read(4))[0]))
    if msg.get("type") == "error":
        raise RuntimeError(msg["message"])
    return msg


class PlanPlayer:
    """Time-interpolated joint targets (wrist pose slerp, finger linear) from a plan dict."""

    def __init__(self, plan, sides, joint_names, semantics, lead_s=0.0, finger_lead_s=0.0):
        self.flead = finger_lead_s
        self.t = plan["time_s"]
        self.lead = lead_s
        self.sides = sides
        self.joint_names = joint_names
        self.slerp, self.pos, self.fing, self.fnames = {}, {}, {}, {}
        for s in ("left", "right"):
            hand = semantics["hands"][s]
            self.fnames[s] = hand["fingers"]["joints"]
            self.pos[s] = plan.get(f"{s}_Pc", plan[f"{s}_P"])
            self.fing[s] = plan[f"{s}_F"]
            self.slerp[s] = Slerp(self.t, R.from_quat(plan.get(f"{s}_Qc", plan[f"{s}_Q"]), scalar_first=True))
            self.wrist = getattr(self, "wrist", {})
            self.wrist[s] = hand["arm"]["joints"][0]

    def targets(self, time_s):
        tq = float(np.clip(time_s + self.lead, self.t[0], self.t[-1]))
        out = {}
        for s in ("left", "right"):
            p = [float(np.interp(tq, self.t, self.pos[s][:, k])) for k in range(3)]
            q = self.slerp[s]([tq]).as_quat(scalar_first=True)[0]
            out[self.wrist[s]] = p + [float(x) for x in q / np.linalg.norm(q)]
            tf = float(np.clip(time_s + self.flead, self.t[0], self.t[-1]))
            for k, n in enumerate(self.fnames[s]):
                out[n] = float(np.interp(tf, self.t, self.fing[s][:, k]))
        return {n: out[n] for n in self.joint_names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--method", default="keypoint-ik-ff")
    ap.add_argument("--plan", default=None, help="Cached plan .npz (built if missing)")
    ap.add_argument("--control-hz", type=float, default=150.0)
    ap.add_argument("--lead-s", type=float, default=0.008, help="Wrist target time lead (mean action lag)")
    ap.add_argument("--finger-lead-s", type=float, default=0.02, help="Finger target time lead (servo lag)")
    args = ap.parse_args()

    import h2r_io
    from planner import build_plan
    task = h2r_io.load_task(args.task)
    plan_path = Path(args.plan) if args.plan else None
    if plan_path and plan_path.exists():
        plan = dict(np.load(plan_path))
    else:
        plan = build_plan(task)
        if plan_path:
            np.savez(plan_path, **plan)
    digest = hashlib.sha256(b"".join(np.ascontiguousarray(plan[k]).tobytes() for k in sorted(plan))).hexdigest()

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        assert hello["protocol"] == PROTOCOL
        player = PlanPlayer(plan, hello["hand_sides"], hello["joint_names"], task.robot.semantics, args.lead_s, args.finger_lead_s)
        init = player.targets(0.0)
        send(stream, {
            "type": "start", "task_id": hello["task_id"],
            "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": args.method,
                        "controller": {"name": "main.py", "plan_sha256": digest}},
            "requirements": {"bodies": [], "contacts": False, "control_dt_s": 1.0 / args.control_hz},
            "initial_robot": {e["episode_id"]: init for e in hello["episodes"]},
        })
        frames = receive(stream)
        while not frames["done"]:
            send(stream, {"type": "step", "commands": {
                f["episode_id"]: {"tick": f["tick"], "joint_targets": player.targets(f["time_s"] + 1.0 / args.control_hz)}
                for f in frames["episodes"] if not f["done"]}})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} tick {f['tick']} {f.get('detail', '')}")


if __name__ == "__main__":
    main()
