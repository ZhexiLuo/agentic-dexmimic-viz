"""h2r-bench controller: keypoint-IK retargeting + closed-loop wrist servo compensation + contact squeeze.

    python main.py --task <task dir> --socket /tmp/h2r_x.sock --method <method>

The plan (per-frame wrist poses and finger joints for both hands) is produced by `retarget_ik.retarget` and cached
in `plan_<task_id>.npz` next to this file. `grasp.py` adds the grasp shaping and wrist compensation online.
"""
import argparse
import hashlib
import json
import os
import socket
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import h2r_io  # noqa: E402
from h2r_io import client  # noqa: E402
import mujoco  # noqa: E402

import retarget_ik  # noqa: E402
import grasp  # noqa: E402

CONTROL_DT = 1.0 / 60.0
# object-frame look-ahead of contact keypoints (see retarget_ik.object_lead_targets)
LEAD_CFG = {"lead_frames": 3, "radius": 0.02}
# lid driving: right thumb tip (keypoint 4) opens, right index tip (keypoint 8) closes
LID_CFG = {"right": {"lead_frames": 4, "behind": 0.006, "open_tip": 4, "close_tip": 8, "mode": "radial",
                    "press": 0.016}}


def build_plan(task_dir, cache=True):
    task = h2r_io.load_task(task_dir)
    tag = hashlib.sha256(json.dumps([LEAD_CFG, LID_CFG], sort_keys=True).encode()).hexdigest()[:8]
    path = os.path.join(HERE, f"plan_{task.task_id[:16]}_{tag}.npz")
    if cache and os.path.exists(path):
        return task, dict(np.load(path, allow_pickle=False))
    model = mujoco.MjModel.from_xml_path(os.path.join(task_dir, "scene.xml"))
    res = retarget_ik.retarget(model, task.demo, task.hand_sides, lead=LEAD_CFG, lid=LID_CFG)
    plan = {"time_s": np.asarray(task.demo.time_s)}
    for side, v in res.items():
        plan[f"{side}_wrist"] = v["wrist"]
        plan[f"{side}_fingers"] = v["fingers"]
        plan[f"{side}_errors"] = v["errors"]
    plan = grasp.augment_plan(model, task, plan)
    if cache:
        np.savez(path, **plan)
    return task, plan


def file_sha256(paths):
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--socket", help="evaluate-server socket (omit with --plan-only)")
    ap.add_argument("--plan-only", action="store_true", help="build and cache the plan, then exit")
    ap.add_argument("--method", default="kpik-wristcomp")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    task, plan = build_plan(args.task, cache=not args.no_cache)
    if args.plan_only:
        print("plan ready")
        return
    sha = file_sha256([os.path.join(HERE, f) for f in ("retarget_ik.py", "grasp.py", "main.py")])

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = client.receive(stream)
        names = hello["joint_names"]
        ctrl = grasp.Controller(hello, task, plan, CONTROL_DT)
        init = ctrl.initial_pose()
        start = client.start_request(
            hello, method=args.method,
            controller={"name": "kpik-wristcomp", "plan_sha256": sha},
            initial_robot={e["episode_id"]: init for e in hello["episodes"]},
            control_dt_s=CONTROL_DT, bodies=ctrl.bodies)
        client.send(stream, start)
        frames = client.receive(stream)
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                cmds[f["episode_id"]] = {"tick": f["tick"], "joint_targets": ctrl.targets(f)}
            client.send(stream, {"type": "step", "commands": cmds})
            frames = client.receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} tick {f['tick']} {f.get('detail', '')}")


if __name__ == "__main__":
    main()
