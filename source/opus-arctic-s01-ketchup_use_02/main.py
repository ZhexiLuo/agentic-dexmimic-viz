"""h2r-bench controller: keypoint-IK retargeting + wrist servo feed-forward + contact-gated finger squeeze.

    python main.py --task <task_dir> --socket /tmp/h2r_x.sock --method <method-name>

Open-loop plan computed at start-up from the task's human reference (no neural networks).
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import mujoco  # noqa: E402
import h2r_io  # noqa: E402
from h2r_io.client import send, receive  # noqa: E402

from retarget import retarget  # noqa: E402
from plan import build_plan  # noqa: E402
from grasp import squeeze_offsets, wrist_push_offsets  # noqa: E402

MANO_TO_BENCH = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
PHYSICS_STEPS_PER_CONTROL = 2
CONFIG = dict(ff_gain=1.0, smooth_k=3, squeeze_gain=0.6, push_m=0.035, lead_s=0.0)


def source_sha256():
    h = hashlib.sha256()
    for name in ("retarget.py", "plan.py", "grasp.py", "main.py"):
        with open(os.path.join(HERE, name), "rb") as f:
            h.update(f.read())
    h.update(json.dumps(CONFIG, sort_keys=True).encode())
    return h.hexdigest()


def make_plan(task_dir, control_dt, config=CONFIG):
    task = h2r_io.load_task(task_dir)
    model = mujoco.MjModel.from_xml_path(os.path.join(task_dir, "scene.xml"))
    sem = task.robot.semantics
    sides = tuple(task.hand_sides)
    all_sides = tuple(sem["hands"].keys())
    fj = {s: sem["hands"][s]["fingers"]["joints"] for s in all_sides}
    kps = {s: np.asarray(task.demo.hands[s].joints_m)[:, MANO_TO_BENCH] for s in sides}
    q0 = model.key_qpos[0].copy() if model.nkey else model.qpos0.copy()
    ik, errs = retarget(model, sides, fj, kps, q0)
    ref_t = np.asarray(task.demo.time_s)
    sq = squeeze_offsets(model, task, ik, config["squeeze_gain"]) if config["squeeze_gain"] > 0 else None
    if config["push_m"] > 0:
        push = wrist_push_offsets(model, task, config["push_m"])
        ik = {s: (np.concatenate([w[:, :3] + push[s], w[:, 3:]], 1), f) for s, (w, f) in ik.items()}
    times, plan = build_plan(model, sem["pose_servos"], ref_t, ik, control_dt,
                             ff_gain=config["ff_gain"], smooth_k=config["smooth_k"], squeeze=sq)
    return task, times, plan, fj, errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--method", default="keypoint-ik-squeeze")
    ap.add_argument("--config", default=None, help="JSON overrides of CONFIG")
    args = ap.parse_args()
    if args.config:
        CONFIG.update(json.loads(args.config))

    import socket
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        dt = float(hello["dt_s"]) * PHYSICS_STEPS_PER_CONTROL
        task, times, plan, fj, _ = make_plan(args.task, dt)
        names, controls = hello["joint_names"], hello["joint_controls"]
        lead = int(round(CONFIG["lead_s"] / dt))

        def targets(k):
            k = min(max(k + lead, 0), len(times) - 1)
            out = {}
            for side, (pose, fing) in plan.items():
                out[f"{side}_wrist_joint"] = [float(v) for v in pose[k]]
                for n, v in zip(fj[side], fing[k]):
                    out[n] = float(v)
            for n, c in zip(names, controls):  # unused joints (none for a bimanual task)
                if n not in out:
                    out[n] = [0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0] if c == "pose" else 0.0
            return out

        init = targets(0)
        send(stream, {
            "type": "start", "task_id": hello["task_id"],
            "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": args.method,
                        "controller": {"name": "keypoint-ik-squeeze/main.py", "source_sha256": source_sha256(),
                                       "config": CONFIG}},
            "requirements": {"bodies": [], "contacts": False, "control_dt_s": dt},
            "initial_robot": {e["episode_id"]: init for e in hello["episodes"]},
        })
        frames = receive(stream)
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                k = int(round(f["time_s"] / dt)) + 1
                cmds[f["episode_id"]] = {"tick": f["tick"], "joint_targets": targets(k)}
            send(stream, {"type": "step", "commands": cmds})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} at tick {f['tick']}", flush=True)


if __name__ == "__main__":
    main()
