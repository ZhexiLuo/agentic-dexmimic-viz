"""DexRetargetBench controller client: keypoint-IK retargeting + pose-servo feedforward playback.

    python main.py --task <task dir> --socket /tmp/h2r.sock --method <method>
"""

import argparse
import hashlib
import json
import os
import socket
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import h2r_io  # noqa: E402
from policy import build_plan, Policy  # noqa: E402
from grasp import SPOON  # noqa: E402

PROTOCOL = "h2r-evaluation-v2"
CONTROL_DT_STEPS = 5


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--method", default="kp-ik-ff")
    ap.add_argument("--plan-cache", default=None, help="Optional npz to save the computed plan")
    args = ap.parse_args()

    t0 = time.time()
    task = h2r_io.load_task(args.task)
    plan = build_plan(task)
    if args.plan_cache:
        np.savez(args.plan_cache, **plan)
    print(f"[main] plan built in {time.time() - t0:.1f}s", flush=True)
    digest = hashlib.sha256()
    for name in sorted(os.listdir(HERE)):
        if name.endswith(".py"):
            with open(os.path.join(HERE, name), "rb") as f:
                digest.update(f.read())

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        assert hello["protocol"] == PROTOCOL
        dt_ctrl = CONTROL_DT_STEPS * hello["dt_s"]
        policy = Policy(task, plan, hello["joint_names"], dt_ctrl)
        # q-layout offset of the right wrist pose in robot_q (a pose joint takes 7 columns)
        offset, wrist_col = 0, None
        for name, unit in zip(hello["joint_names"], hello["joint_units"]):
            if name == "right_wrist_joint":
                wrist_col = offset
            offset += 7 if unit == "pose_wxyz" else 1
        spoon_body = "object_" + SPOON
        bodies = [spoon_body] if spoon_body in hello["observation"]["bodies"] else []
        if not bodies:
            print("[main] spoon body not observable; running open loop", flush=True)
        init = policy.initial()
        send(stream, {
            "type": "start", "task_id": hello["task_id"],
            "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": args.method,
                        "controller": {"name": "kp-ik-ff main.py", "source_sha256": digest.hexdigest()}},
            "requirements": {"bodies": bodies, "contacts": False, "control_dt_s": dt_ctrl},
            "initial_robot": {e["episode_id"]: init for e in hello["episodes"]},
        })
        frames = receive(stream)
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                ep = f["episode_id"]
                if bodies and f.get("bodies") and spoon_body in f["bodies"]:
                    policy.observe(ep, f["robot_q"][wrist_col:wrist_col + 7], f["bodies"][spoon_body][:7])
                cmds[ep] = {"tick": f["tick"], "joint_targets": policy.targets(f["time_s"], ep)}
            send(stream, {"type": "step", "commands": cmds})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} tick {f['tick']}", flush=True)


if __name__ == "__main__":
    main()
