"""DexRetargetBench controller: keypoint-IK retargeting + wrist-lead feedforward streaming client.

Usage:
    python main.py --task <task_dir> --socket /tmp/h2r_x.sock [--method NAME]

Plans the whole trajectory offline (retarget.py), then streams joint targets to the evaluation server.
Only the standard library, NumPy, SciPy, MuJoCo and the supplied h2r_io loader are used (no neural networks).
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

from retarget import retarget, HandIK  # noqa: E402
from grasp import refine_plan  # noqa: E402
from feedback import ObjectFeedback, OnlineGraspIK  # noqa: E402
from grasp import box_half_extents  # noqa: E402

PROTOCOL = "h2r-evaluation-v2"
METHOD = "kp-ik-grasp"
CONFIG = dict(control_hz=30.0, wrist_lead_s=0.0, finger_lead_s=0.0,
              fb_gain=0.0, fb_max_rot_deg=12.0, fb_max_trans_m=0.015, fb_ki=0.0,
              obj_rel_alpha=0.0)
# Parked pose of a non-participating hand: away from the table and object.
PARK = {"left": [0.09, -0.75, 1.30], "right": [0.09, 0.55, 1.30]}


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


def build_plan(task, cfg):
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    q0 = model.qpos0.copy()
    sides = list(task.hand_sides)
    for side in ("left", "right"):
        if side not in sides:
            a = model.joint(f"{side}_wrist_joint").qposadr[0]
            q0[a:a + 3] = PARK[side]
            q0[a + 3:a + 7] = [1, 0, 0, 0]
    plan, solvers = retarget(model, task.demo, sides, q0)
    plan = refine_plan(model, task, plan, solvers, cfg)
    return model, plan, solvers


def targets_at(model, plan, time_s, t_ref, joint_names, joint_controls, cfg):
    def interp(t):
        t = min(max(t, t_ref[0]), t_ref[-1])
        i = min(int(np.searchsorted(t_ref, t, side="right")) - 1, len(t_ref) - 2)
        a = (t - t_ref[i]) / (t_ref[i + 1] - t_ref[i])
        return i, a

    out = {}
    for name, control in zip(joint_names, joint_controls):
        j = model.joint(name)
        adr = j.qposadr[0]
        if control == "pose":
            i, a = interp(time_s + cfg["wrist_lead_s"])
            p = (1 - a) * plan[i, adr:adr + 3] + a * plan[i + 1, adr:adr + 3]
            q0, q1 = plan[i, adr + 3:adr + 7], plan[i + 1, adr + 3:adr + 7]
            if np.dot(q0, q1) < 0:
                q1 = -q1
            q = (1 - a) * q0 + a * q1
            q /= np.linalg.norm(q)
            out[name] = [float(x) for x in p] + [float(x) for x in q]
        elif control == "velocity":
            out[name] = 0.0
        else:
            i, a = interp(time_s + cfg["finger_lead_s"])
            out[name] = float((1 - a) * plan[i, adr] + a * plan[i + 1, adr])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--method", default=METHOD)
    ap.add_argument("--plan-out", default=None, help="Optional .npz to save the planned qpos")
    ap.add_argument("--config", default=None, help="Optional JSON overriding CONFIG")
    args = ap.parse_args()

    cfg = dict(CONFIG)
    if args.config:
        cfg.update(json.loads(args.config))
    task = h2r_io.load_task(args.task)
    model, plan, solvers = build_plan(task, cfg)
    t_ref = np.asarray(task.demo.time_s, float)
    digest = hashlib.sha256(plan.astype(np.float64).tobytes()).hexdigest()
    if args.plan_out:
        np.savez(args.plan_out, plan=plan, time_s=t_ref)

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        if hello.get("protocol") != PROTOCOL:
            raise RuntimeError(f"Unsupported protocol: {hello.get('protocol')}")
        names, controls = hello["joint_names"], hello["joint_controls"]
        global BODY
        BODY = f"object_{task.demo.part_order[0]}"
        dt = hello["dt_s"]
        steps = max(1, int(round(1.0 / cfg["control_hz"] / dt)))
        init = targets_at(model, plan, 0.0, t_ref, names, controls, dict(cfg, wrist_lead_s=0.0, finger_lead_s=0.0))
        send(stream, {
            "type": "start", "task_id": hello["task_id"],
            "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": args.method,
                        "controller": {"name": "main.py", "plan_sha256": digest, "config": cfg}},
            "requirements": {"bodies": [BODY], "contacts": False, "control_dt_s": steps * dt},
            "initial_robot": {e["episode_id"]: init for e in hello["episodes"]},
        })
        frames = receive(stream)
        print("observation:", json.dumps(hello.get("observation"))[:2000], flush=True)
        part = task.demo.part_order[0]
        ref_p, ref_q = task.demo.part_pose(part)
        fb = {e["episode_id"]: ObjectFeedback(cfg, t_ref, np.asarray(ref_p), np.asarray(ref_q))
              for e in hello["episodes"]}
        online = None
        if cfg["obj_rel_alpha"] > 0 or cfg.get("online_squeeze_m", 0.0) > 0:
            half = box_half_extents(model, BODY)
            online = {e["episode_id"]: [OnlineGraspIK(model, solvers[s], task.demo, s, half, cfg)
                                        for s in task.hand_sides] for e in hello["episodes"]}
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                # target for the end of this control period
                tt = f["time_s"] + steps * dt
                tg = targets_at(model, plan, tt, t_ref, names, controls, cfg)
                obj = (f.get("bodies") or {}).get(BODY)
                if obj is not None and cfg["fb_gain"] > 0:
                    fb[f["episode_id"]].apply(f["time_s"], obj, tg, [n for n, c in zip(names, controls)
                                                                   if c == "pose" and n.split("_")[0] in task.hand_sides])
                if online is not None and obj is not None:
                    i = int(np.clip(round(tt * 30.0), 0, len(plan) - 1))
                    for g in online[f["episode_id"]]:
                        g.apply(tt, obj, plan[i], tg)
                cmds[f["episode_id"]] = {"tick": f["tick"], "joint_targets": tg}
            send(stream, {"type": "step", "commands": cmds})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} (seed {f['seed']}): {f.get('reason')} at tick {f['tick']} {f.get('detail')}")


if __name__ == "__main__":
    main()
