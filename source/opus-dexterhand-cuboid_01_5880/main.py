"""h2r-bench controller: IK-retargeted MANO hand with wrist-servo feedforward and grip shaping.

Usage:
    python main.py --task <task_dir> --socket /tmp/h2r_x.sock --method <name>
"""
import argparse
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import h2r_io  # noqa: E402
from h2r_io.client import send, receive  # noqa: E402
from planner import build_plan  # noqa: E402
from controller import DEFAULTS, make_controller  # noqa: E402


def source_sha256():
    h = hashlib.sha256()
    for name in sorted(["main.py", "planner.py", "retarget_ik.py", "controller.py", "config.json",
                        "optimized_plan.npz"]):
        p = HERE / name
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--method", default="ik-objloop-grip")
    ap.add_argument("--config", default=str(HERE / "config.json"))
    ap.add_argument("--plan-cache", default=None, help="IK plan cache (development; ignored when --plan is given)")
    ap.add_argument("--plan", default=None, help="Optimised plan npz (default: optimized_plan.npz next to main.py)")
    args = ap.parse_args()
    cfg = dict(DEFAULTS)
    if args.config and Path(args.config).exists():
        cfg.update(json.loads(Path(args.config).read_text()))
    task = h2r_io.load_task(args.task)
    side = task.hand_sides[0]
    t0 = time.time()
    plan = None
    if args.plan:
        z = np.load(args.plan, allow_pickle=True)
        plan = {k: z[k] for k in z.files}
        plan["finger_names"] = list(plan["finger_names"])
    elif args.plan_cache and Path(args.plan_cache).exists():
        z = np.load(args.plan_cache, allow_pickle=True)
        plan = {k: z[k] for k in z.files}
        plan["finger_names"] = list(plan["finger_names"])
    opt = HERE / "optimized_plan.npz"
    if plan is None and cfg.get("use_optimized", True) and opt.exists():
        z = np.load(opt, allow_pickle=True)
        plan = {k: z[k] for k in z.files}
        plan["finger_names"] = list(plan["finger_names"])
    if plan is None:
        plan = build_plan(task, side, contact_w=cfg["contact_w"])
        if args.plan_cache:
            np.savez(args.plan_cache, **plan)
    print(f"plan ready in {time.time() - t0:.1f}s", flush=True)

    ctl = make_controller(task, plan, cfg)

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names, controls = hello["joint_names"], hello["joint_controls"]
        dt = hello["dt_s"] * cfg["control_dt_ticks"]
        obj_body = task.demo.objects[task.demo.part_order[0]].root_body
        other = [s for s in ("left", "right") if s != side][0]
        table = hello.get("environment", {}).get("table", {}).get("pos_m") or [0, 0, 0.75]

        p0, q0, f0 = ctl.wrist_command(0.0)
        p0, q0 = ctl.pos[0], ctl.rot[0].as_quat(scalar_first=True)
        park = [table[0] + cfg["park_offset"][0], table[1] + (1 if other == "right" else -1) * cfg["park_offset"][1],
                table[2] + cfg["park_offset"][2] + 0.2, 1.0, 0.0, 0.0, 0.0]
        fmap = dict(zip(ctl.finger_names, f0))

        def targets(pc, qc, f):
            fm = dict(zip(ctl.finger_names, f))
            out = {}
            for n, c in zip(names, controls):
                if n == f"{side}_wrist_joint":
                    out[n] = [float(x) for x in pc] + [float(x) for x in qc]
                elif n == f"{other}_wrist_joint":
                    out[n] = park
                elif n in fm:
                    out[n] = float(fm[n])
                else:
                    out[n] = 0.0
            return out

        init = targets(p0, q0, f0)
        send(stream, {"type": "start", "task_id": hello["task_id"],
                      "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": args.method,
                                  "controller": {"name": "ik-cem-objloop", "artifact_sha256": source_sha256(),
                                                 "config": cfg}},
                      "requirements": {"bodies": [obj_body], "contacts": False, "control_dt_s": dt},
                      "initial_robot": {e["episode_id"]: init for e in hello["episodes"]}})
        frames = receive(stream)
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                ts = f["time_s"] + dt  # command for the end of this control period
                off = ctl.update_offset(f["episode_id"], f["time_s"], (f.get("bodies") or {}).get(obj_body), dt)
                pc, qc, fing = ctl.wrist_command(ts, off)
                cmds[f["episode_id"]] = {"tick": f["tick"], "joint_targets": targets(pc, qc, fing)}
            send(stream, {"type": "step", "commands": cmds})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} tick {f['tick']} {f.get('detail')}")


if __name__ == "__main__":
    main()
