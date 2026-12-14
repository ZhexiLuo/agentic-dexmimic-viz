"""DexRetargetBench controller: keypoint-IK retargeting with feed-forward wrist servo tracking and contact squeeze.

Usage:
    python main.py --task <task_dir> --socket /tmp/h2r_x.sock [--method NAME] [--cache DIR]

Steps: (1) build the bench's human hand reference with `h2r-bench prepare-metrics` (or reuse --reference),
(2) solve keypoint IK for both hands on every 30 Hz frame (plan_ik / keypoint_ik), (3) add finger squeeze offsets
where the human hand touches the object (grasp_squeeze), (4) serve the plan over the evaluation socket with wrist
velocity/acceleration feed-forward (tracking).
"""

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import mujoco  # noqa: E402
import h2r_io  # noqa: E402
from h2r_io.client import send, receive  # noqa: E402

from tracking import Plan  # noqa: E402
import plan_ik  # noqa: E402
import grasp_squeeze  # noqa: E402
import squeeze_ik  # noqa: E402

METHOD = "keypoint-ik-ff-squeeze"
CONTROL_DT = 1 / 60
CONFIG = {"squeeze_depth_m": 0.01, "contact_on_m": 0.03, "contact_off_m": 0.05, "ff": 1.0, "lead_s": 0.017,
          "fb_k_pos": 0.0, "fb_k_rot": 0.0, "fb_gate_m": 0.1}  # object feedback disabled (hurt hand tracking)
OBJECT_BODY = "object_bottom"


def build_reference(task_dir, cache):
    ref = cache / "grid_reference.npz"
    if ref.exists():
        return ref
    exe = shutil.which("h2r-bench") or str(pathlib.Path(sys.executable).parent / "h2r-bench")
    out = pathlib.Path(tempfile.mkdtemp(prefix="spec_", dir=cache))
    shutil.rmtree(out)
    subprocess.run([exe, "prepare-metrics", f"task={task_dir}", f"output={out}"], check=True,
                   stdout=subprocess.DEVNULL)
    shutil.copy(out / "grid_reference.npz", ref)
    shutil.copy(out / "surface_points.npz", cache / "surface_points.npz")
    shutil.rmtree(out, ignore_errors=True)
    return ref


def build_plan(task_dir, cache):
    planf = cache / "plan.npz"
    if planf.exists():
        return planf
    ref = build_reference(task_dir, cache)
    raw = cache / "plan_ik.npz"
    if not raw.exists():
        plan_ik.plan(task_dir, ref, raw)
    # Contact distances of the human fingertips to the object (no flexion offsets: gain 0).
    grasp_squeeze.add_squeeze(task_dir, raw, ref, cache / "plan_contacts.npz", gain=0.0)
    pl = dict(np.load(cache / "plan_contacts.npz"))
    model = mujoco.MjModel.from_xml_path(str(pathlib.Path(task_dir) / "scene.xml"))
    sem = json.loads((pathlib.Path(task_dir) / "compiled.json").read_text())
    fj = {s: [n for n in sem["robot"]["joint_order"] if n.startswith(s + "_") and n != f"{s}_wrist_joint"]
          for s in ("left", "right")}
    refd = np.load(ref)
    pl["qpos"], _ = squeeze_ik.solve(model, pl["qpos"], refd, ("left", "right"), fj,
                                     depth_m=CONFIG["squeeze_depth_m"], on_m=CONFIG["contact_on_m"],
                                     off_m=CONFIG["contact_off_m"])
    pl["object_ref"] = refd["poses"][:, 0]
    np.savez(planf, **pl)
    return planf


def make_plan(task, planf):
    model = mujoco.MjModel.from_xml_path(str(pathlib.Path(task.path) / "scene.xml"))
    sem = task.robot.semantics
    sides = tuple(task.hand_sides)
    fj = {s: [n for n in sem["joint_names"] if n.startswith(s + "_") and n != f"{s}_wrist_joint"] for s in sides}
    pl = np.load(planf)
    plan = Plan(model, pl["qpos"], 1 / 30, sides, fj, sem["pose_servos"], squeeze=None, lead_s=CONFIG["lead_s"])
    # Object feedback weight per hand: how close the human hand is to the object (smoothed).
    cw = {}
    for s in sides:
        d = pl[f"contact_dist_{s}"].min(1)
        w = np.clip((0.035 - d) / 0.015, 0, 1)
        cw[s] = np.convolve(np.pad(w, (4, 4), mode="edge"), np.ones(9) / 9, mode="valid")
    plan.set_object_feedback(pl["object_ref"], cw, k_pos=CONFIG["fb_k_pos"], k_rot=CONFIG["fb_k_rot"])
    plan.fb["gate_m"] = CONFIG["fb_gate_m"]
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--method", default=METHOD)
    ap.add_argument("--cache", default=str(HERE / "cache"))
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    cache = pathlib.Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    task = h2r_io.load_task(args.task)
    planf = build_plan(pathlib.Path(args.task), cache)
    if args.plan_only:
        return
    plan = make_plan(task, planf)
    digest = hashlib.sha256(pathlib.Path(planf).read_bytes()).hexdigest()

    import socket
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names, controls = hello["joint_names"], hello["joint_controls"]
        lo = {n: r[0] for n, r, l in zip(names, hello["ctrl_range"], hello["ctrl_limited"]) if l}
        hi = {n: r[1] for n, r, l in zip(names, hello["ctrl_range"], hello["ctrl_limited"]) if l}

        def targets(t, ff, obj=None):
            tg = plan.targets(t, ff=ff, obj_obs=obj)
            out = {}
            for n, c in zip(names, controls):
                v = tg.get(n, 0.0)
                if c == "position" and n in lo:
                    v = float(min(max(v, lo[n]), hi[n]))
                out[n] = v
            return out

        init = targets(0.0, 0.0)
        send(stream, {"type": "start", "task_id": hello["task_id"],
                      "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": args.method,
                                  "controller": {"name": "main.py", "plan_sha256": digest, "config": CONFIG}},
                      "requirements": {"bodies": [OBJECT_BODY], "contacts": False, "control_dt_s": CONTROL_DT},
                      "initial_robot": {e["episode_id"]: init for e in hello["episodes"]}})
        frames = receive(stream)
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                cmds[f["episode_id"]] = {"tick": f["tick"], "joint_targets": targets(f["time_s"], CONFIG["ff"],
                                                                         f["bodies"][OBJECT_BODY][:7])}
            send(stream, {"type": "step", "commands": cmds})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} {f.get('detail', '')}")


if __name__ == "__main__":
    main()
