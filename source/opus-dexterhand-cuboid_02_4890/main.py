"""h2r-bench controller: plays a precomputed per-frame retargeting plan (wrist pose + finger joints).

    python main.py --task <task_dir> --socket /tmp/h2r.sock [--plan plan.npz] [--method NAME]

Without --plan the plan is computed from the task (kinematic retargeting, see planner.py).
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

PROTOCOL = "h2r-evaluation-v2"
METHOD = "ik-retarget-grasp"
RIGHT_PARK = [0.06, -0.65, 1.35, 1.0, 0.0, 0.0, 0.0]  # unused right hand: parked far from the object


def send(stream, message):
    payload = json.dumps(message, allow_nan=False).encode()
    stream.sendall(struct.pack(">I", len(payload)) + payload)


def receive(stream):
    def read(n):
        data = b""
        while len(data) < n:
            chunk = stream.recv(n - len(data))
            if not chunk:
                raise ConnectionError("server closed the connection")
            data += chunk
        return data
    msg = json.loads(read(struct.unpack(">I", read(4))[0]))
    if msg.get("type") == "error":
        raise RuntimeError(msg["message"])
    return msg


class Plan:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.wpos, self.wquat, self.fq = z["wpos"], z["wquat"], z["fq"]
        self.finger_names = [str(s) for s in z["finger_names"]]
        self.sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def targets(self, frame, hello):
        frame = int(np.clip(frame, 0, len(self.wpos) - 1))
        q = self.wquat[frame] / np.linalg.norm(self.wquat[frame])
        out = {}
        fmap = dict(zip(self.finger_names, self.fq[frame]))
        for name, lo_hi, lim, ctrl in zip(hello["joint_names"], hello["ctrl_range"], hello["ctrl_limited"],
                                          hello["joint_controls"]):
            if name == "left_wrist_joint":
                out[name] = [float(v) for v in self.wpos[frame]] + [float(v) for v in q]
            elif name == "right_wrist_joint":
                out[name] = list(RIGHT_PARK)
            elif ctrl == "pose":
                raise RuntimeError(f"unexpected pose joint {name}")
            elif name in fmap:
                out[name] = float(fmap[name])
            else:  # unused right fingers: open, within range
                out[name] = float(min(max(0.0, lo_hi[0]), lo_hi[1])) if lim else 0.0
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--plan", default=None, help="precomputed plan .npz (default: compute from the task)")
    ap.add_argument("--method", default=METHOD)
    ap.add_argument("--lead", type=int, default=1, help="frames of look-ahead in the target")
    args = ap.parse_args()

    plan_path = args.plan
    if plan_path is None:
        import planner
        plan_path = str(HERE / "plan.npz")
        planner.build_plan(args.task, plan_path)
    plan = Plan(plan_path)

    with socket.socket(socket.AF_UNIX) as s:
        s.connect(args.socket)
        hello = receive(s)
        assert hello["protocol"] == PROTOCOL, hello.get("protocol")
        dt = hello["dt_s"]
        ticks_per_frame = int(round((1 / 30.0) / dt))
        init = plan.targets(0, hello)
        send(s, {"type": "start", "task_id": hello["task_id"],
                 "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": args.method,
                             "controller": {"name": "main.py", "plan_sha256": plan.sha256}},
                 "requirements": {"bodies": [], "contacts": False, "control_dt_s": ticks_per_frame * dt},
                 "initial_robot": {e["episode_id"]: init for e in hello["episodes"]}})
        frames = receive(s)
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                frame = f["tick"] // ticks_per_frame + args.lead
                cmds[f["episode_id"]] = {"tick": f["tick"], "joint_targets": plan.targets(frame, hello)}
            send(s, {"type": "step", "commands": cmds})
            frames = receive(s)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} tick {f['tick']}")


if __name__ == "__main__":
    main()
