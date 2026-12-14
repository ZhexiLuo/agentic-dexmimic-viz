"""h2r-bench controller client: keypoint/contact IK plan + feed-forward wrist servo + squeeze grasp.

    python main.py --task <task dir> --socket /tmp/h2r_x.sock [--method <name>] [--plan assets/plan.npz]

Rebuilds the plan with build_plan.py when --plan does not exist. One connection serves all evaluation episodes;
each episode gets its own Controller instance (independent integral state).
"""
import argparse
import hashlib
import json
import os
import socket
import sys

import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from controller import Controller  # noqa: E402

METHOD = "keypoint-contact-ik-ffservo"
CONTROL_STEPS = 2          # control period = 2 physics steps (1/150 s at the nominal 300 Hz)


def load_plan(task_dir, path):
    if not os.path.isfile(path):
        from build_plan import build
        arrays = build(task_dir)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez(path, **arrays)
    return dict(np.load(path)), path


def layout(hello):
    cols, c = {}, 0
    for name, unit in zip(hello["joint_names"], hello["joint_units"]):
        w = 7 if unit == "pose_wxyz" else 1
        cols[name] = slice(c, c + w)
        c += w
    return cols


def main():
    import h2r_io
    from h2r_io.client import send, receive, start_request

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--method", default=METHOD)
    ap.add_argument("--plan", default=os.path.join(HERE, "assets", "plan.npz"))
    ap.add_argument("--params", default=os.path.join(HERE, "assets", "params.json"))
    args = ap.parse_args()

    task = h2r_io.load_task(args.task)
    plan, plan_path = load_plan(args.task, args.plan)
    params = json.load(open(args.params)) if os.path.isfile(args.params) else {}
    sides = tuple(task.hand_sides)
    sem = task.robot.semantics
    servos = {s: sem["pose_servos"][f"{s}_wrist_joint"] for s in ("left", "right")}

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        cols = layout(hello)
        rng = dict(zip(names, hello["ctrl_range"]))
        lim = dict(zip(names, hello["ctrl_limited"]))
        all_sides = ("left", "right")
        # finger joint bounds per hand in plan order (ctrl ranges)
        bounds = {}
        for s in all_sides:
            fn = [str(n) for n in plan[f"{s}_finger_names"]]
            lo = np.array([rng[n][0] if lim[n] else -np.inf for n in fn])
            hi = np.array([rng[n][1] if lim[n] else np.inf for n in fn])
            bounds[s] = (lo, hi)
        dt = hello["dt_s"]
        sha = hashlib.sha256(open(plan_path, "rb").read()).hexdigest()
        ctrls = {e["episode_id"]: Controller(plan, servos, all_sides, bounds, params) for e in hello["episodes"]}

        def targets(ctrl, out):
            tg = {}
            for s in all_sides:
                tg[f"{s}_wrist_joint"] = [float(v) for v in out[s][0]]
                for n, v in zip(plan[f"{s}_finger_names"], out[s][1]):
                    tg[str(n)] = float(v)
            return tg

        initial = {}
        for eid, c in ctrls.items():
            init = {}
            for s in all_sides:
                pose, fingers = c.initial(s)
                init[s] = (pose, fingers)
            initial[eid] = targets(c, init)
        request = start_request(hello, method=args.method,
                                controller={"name": METHOD, "plan_sha256": sha, "participating_hands": list(sides)},
                                initial_robot=initial, control_dt_s=CONTROL_STEPS * dt,
                                bodies=["object_bottom"])
        send(stream, request)
        frames = receive(stream)
        while not frames["done"]:
            commands = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                c = ctrls[f["episode_id"]]
                q = f["robot_q"]
                obs, pose_obs = {}, {}
                for s in all_sides:
                    w = np.array(q[cols[f"{s}_wrist_joint"]])
                    obs[s] = w[:3]
                    pose_obs[s] = (w[:3], R.from_quat(w[[4, 5, 6, 3]]))
                b = np.array(f["bodies"]["object_bottom"])
                obj = (b[:3], R.from_quat(b[[4, 5, 6, 3]]))
                out = c.step(f["tick"] * dt, obs, obj, pose_obs)
                commands[f["episode_id"]] = {"tick": f["tick"], "joint_targets": targets(c, out)}
            send(stream, {"type": "step", "commands": commands})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} {f.get('detail', '')} tick {f['tick']}")


if __name__ == "__main__":
    main()
