"""DexRetargetBench controller client: keypoint-IK retargeting + object-aware plan + closed-loop wrist servo control.

    python main.py --socket /tmp/h2r.sock --task <task dir> [--method NAME] [--plan plan.npz] [--rebuild]

The plan (wrist poses, finger angles, squeeze offsets per 30 Hz frame) is built from the task by `plan.py`
(cached in plan.npz next to this file); the controller in `controller.py` plays it closed loop.
"""
import argparse
import hashlib
import json
import socket
import struct
from pathlib import Path

import numpy as np

import controller as ctl

HERE = Path(__file__).resolve().parent
METHOD = "opus-kpik-objfb3"
CONTROL_DT = 1.0 / 60.0
CONTROLLER_KW = dict(ki_t=0.0, ki_r=0.0, squeeze=0.0, obj_gain=1.0)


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


def load_plan(task_dir, plan_path, rebuild):
    plan_path = Path(plan_path)
    if rebuild or not plan_path.exists():
        import plan as planner
        planner.build_plan(task_dir, plan_path)
    plan = dict(np.load(plan_path, allow_pickle=True))
    return plan, hashlib.sha256(plan_path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--method", default=METHOD)
    ap.add_argument("--plan", default=str(HERE / "plan.npz"))
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    plan, digest = load_plan(args.task, args.plan, args.rebuild)
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names, controls = hello["joint_names"], hello["joint_controls"]
        import h2r_io
        task = h2r_io.load_task(args.task)
        servos = task.robot.semantics["pose_servos"]
        for s in ("left", "right"):
            plan[f"{s}_finger_names"] = np.array(task.robot.semantics["hands"][s]["fingers"]["joints"])
        ctrls = {e["episode_id"]: ctl.PlanController(plan, names, controls, servos, **CONTROLLER_KW)
                 for e in hello["episodes"]}
        dt = round(CONTROL_DT / hello["dt_s"]) * hello["dt_s"]
        send(stream, {
            "type": "start", "task_id": hello["task_id"],
            "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": args.method,
                        "controller": {"name": "main.py", "plan_sha256": digest, "controller_kw": CONTROLLER_KW}},
            "requirements": {"bodies": ["object_bottom"], "contacts": False, "control_dt_s": dt},
            "initial_robot": {eid: c.initial() for eid, c in ctrls.items()},
        })
        frames = receive(stream)
        first = True
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                c = ctrls[f["episode_id"]]
                oq = f.get("object_q") or [0.0]
                body = (f.get("bodies") or {}).get("object_bottom")
                obj = body[:7] if body else None   # observed base pose: xyz + wxyz
                hinge = float(oq[0])               # object_q holds the hinge angle
                if first:
                    print("hello.object:", json.dumps(hello.get("object"))[:400], "object_q0:", oq, "base0:", obj, flush=True)
                    first = False
                cmds[f["episode_id"]] = {"tick": f["tick"],
                                         "joint_targets": c.targets(f["time_s"] + dt, f["robot_q"], dt, obj, hinge)}
            send(stream, {"type": "step", "commands": cmds})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} tick {f['tick']} {f.get('detail', '')}")


if __name__ == "__main__":
    main()
