"""DexRetargetBench controller: keypoint-IK retargeting + feedforward pose-servo playback.

    python main.py --task <task_dir> --socket /tmp/x.sock --method <name> [--plan plan.npz]

Builds the plan (retarget.py) from the task's MANO reference if no cached plan is given, then serves the
evaluation over the h2r-evaluation-v2 socket protocol (one connection, all seeds in lockstep).
"""
import argparse
import hashlib
import json
import socket
from pathlib import Path

import numpy as np

import h2r_io
from h2r_io.client import send, receive
import mujoco

from retarget import retarget, squeeze_fingers
from controller import Controller
from grasp import closure_bias, correction_gates

HERE = Path(__file__).resolve().parent
PARAMS = json.loads((HERE / "params.json").read_text())
CONTROL_DT_STEPS = 3


def build_plan(task_dir, out, contact=None):
    task = h2r_io.load_task(task_dir)
    model = mujoco.MjModel.from_xml_path(str(Path(task_dir) / "scene.xml"))
    res = retarget(task, model, task.hand_sides, contact=contact)
    plan = {"time_s": np.asarray(task.demo.time_s, float), "sides": np.array(task.hand_sides)}
    for side, (poses, fingers, names, errs) in res.items():
        plan[f"{side}_wrist"], plan[f"{side}_fingers"] = poses, fingers
        plan[f"{side}_finger_names"], plan[f"{side}_ik_err"] = np.array(names), errs
    np.savez(out, **plan)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--method", default="kpik-ff")
    ap.add_argument("--plan", default=None, help="Cached plan.npz (built and written here if missing)")
    args = ap.parse_args()

    plan_path = Path(args.plan) if args.plan else HERE / "plan.npz"
    if not plan_path.is_file():
        build_plan(args.task, plan_path, PARAMS.get("contact"))
    plan = dict(np.load(plan_path))
    task = h2r_io.load_task(args.task)
    model = mujoco.MjModel.from_xml_path(str(Path(args.task) / "scene.xml"))
    for side in plan["sides"]:
        plan[f"{side}_bias"] = closure_bias(task, model, plan, str(side), PARAMS)
        sq = PARAMS.get("squeeze", {}).get(str(side))
        if sq:
            plan[f"{side}_fingers"] = squeeze_fingers(task, model, plan, str(side), sq)[0]
    ctl = Controller(model, plan, task.robot.semantics["pose_servos"], PARAMS)
    gates = correction_gates(task, model, [str(s) for s in plan["sides"]], PARAMS)
    ctl.set_object_reference({p: task.demo.part_pose(p) for p in task.demo.part_order}, gates)
    sha = hashlib.sha256(plan_path.read_bytes() + json.dumps(PARAMS, sort_keys=True).encode()).hexdigest()

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names, controls = hello["joint_names"], hello["joint_controls"]
        dt = hello["dt_s"] * CONTROL_DT_STEPS
        lead = PARAMS.get("lead_s", 0.0)

        readable = set(hello.get("observation", {}).get("bodies", []))
        obs_bodies = {p: f"object_{p}" for p in task.demo.part_order if f"object_{p}" in readable}

        layout = h2r_io.joint_layout(task.robot.semantics)
        qcol = {n: layout[n][0] for n in names}
        # robot_q columns follow hello.joint_names, each joint taking its layout width
        offsets, k = {}, 0
        for n in names:
            width = qcol[n].stop - qcol[n].start
            offsets[n] = slice(k, k + width)
            k += width

        def targets(time, frame):
            obs = {p: frame["bodies"][b][:7] for p, b in obs_bodies.items() if b in frame.get("bodies", {})}
            key = frame["episode_id"]
            out = {}
            for side in plan["sides"]:
                wq = frame["robot_q"][offsets[f"{side}_wrist_joint"]]
                ctl.observe_wrist(key, str(side), frame["time_s"], wq[:3], dt)
                out[f"{side}_wrist_joint"] = ctl.wrist_target(side, time + lead, obs, key)
                out.update(ctl.finger_targets(side, time + lead + PARAMS.get("finger_lead_s", 0.0)))
            for n, c in zip(names, controls):
                if n not in out:  # unused hand (not the case here) stays at zero
                    out[n] = 0.0
            return out

        init = {}
        for side in plan["sides"]:
            init[f"{side}_wrist_joint"] = ctl.initial(side)
            init.update(ctl.finger_targets(side, 0.0))
        send(stream, {"type": "start", "task_id": hello["task_id"],
                      "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": args.method,
                                  "controller": {"name": "kpik-ff", "plan_params_sha256": sha}},
                      "requirements": {"bodies": sorted(obs_bodies.values()), "contacts": False, "control_dt_s": dt},
                      "initial_robot": {e["episode_id"]: init for e in hello["episodes"]}})
        frames = receive(stream)
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                cmds[f["episode_id"]] = {"tick": f["tick"], "joint_targets": targets(f["time_s"] + dt, f)}
            send(stream, {"type": "step", "commands": cmds})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} tick {f['tick']} {f.get('detail', '')}")


if __name__ == "__main__":
    main()
