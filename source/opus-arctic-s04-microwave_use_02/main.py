"""DexRetargetBench controller client: keypoint-IK plan + feed-forward / integral wrist servo compensation.

    python main.py --task <task_dir> --socket /tmp/h2r_x.sock [--plan plan.npz] [--method <id>]

The plan (wrist pose + 22 finger joints per hand per 30 Hz reference frame) is computed from the task's MANO demo by
`plan.build_plan` and cached in `plan.npz` next to this file; delete it to recompute (about 5 minutes on one core).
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

from h2r_io import client as wire  # noqa: E402
from controller import Controller, Reference  # noqa: E402

METHOD = "keypoint-ik-ff-servo"
CONTROL_DT = 1.0 / 60.0
OBJECT_BODY = "object_bottom"
CFG = dict(ff=1.0, ki=2.0, imax=0.08, ki_rot=2.0, imax_rot=0.35, meas_delay=0.02,
           load_gain=1.0, load_lead=0.05, squeeze=0.0, near_m=0.02, follow=0.0, follow_near_m=0.03,
           time_lead=0.008, ki_speed=0.15, clamp_m=0.0, door_follow=0.0, door_near_m=0.03, door_max=0.6)


def load_or_build_plan(task_dir, path):
    if os.path.exists(path):
        z = np.load(path)
        sides = [s for s in ("left", "right") if f"{s}_wrist" in z]
        extras = {}
        if "load" in z:
            extras = dict(load=z["load"], obj_z=z["obj_z"], obj_pos=z["obj_pos"], obj_quat=z["obj_quat"], near={s: z[f"{s}_near"] for s in sides},
                          support={s: z[f"{s}_support"] for s in sides})
            if f"{sides[0]}_share" in z:
                extras["share"] = {s: z[f"{s}_share"] for s in sides}
            if "hinge_ref" in z:
                extras.update(hinge_ref=z["hinge_ref"], hinge_axis=z["hinge_axis"], hinge_pos=z["hinge_pos"],
                              door_near={s: z[f"{s}_door_near"] for s in sides})
            if "clamp" in z:
                extras["clamp"] = z["clamp"]
                extras["clamp_dir"] = {s: z[f"{s}_clamp_dir"] for s in sides}
        return z["time_s"], {s: z[f"{s}_wrist"] for s in sides}, {s: z[f"{s}_fingers"] for s in sides}, extras
    from plan import build_plan
    from contact_plan import analyse, clamp_plan, door_proximity
    task, model, plan, errs, targets = build_plan(task_dir)
    arrays = {"time_s": np.asarray(task.demo.time_s)}
    for s, (w, f) in plan.items():
        arrays[f"{s}_wrist"], arrays[f"{s}_fingers"], arrays[f"{s}_ik_err"] = w, f, errs[s]
    near, sup, load, mass, obj_z = analyse(model, task.demo, targets, list(plan))
    clamp, clamp_dir, shares = clamp_plan(task.demo, targets, list(plan), near, sup)
    arrays["clamp"] = clamp
    door = door_proximity(model, task.demo, targets, list(plan))
    if door is not None:
        dn, arrays["hinge_axis"], arrays["hinge_pos"], arrays["hinge_ref"] = door
        for s in plan:
            arrays[f"{s}_door_near"] = dn[s]
    for s in plan:
        arrays[f"{s}_clamp_dir"] = clamp_dir[s]
    for s in plan:
        arrays[f"{s}_near"], arrays[f"{s}_support"], arrays[f"{s}_share"] = near[s], sup[s], shares[s]
    pos0, quat0 = task.demo.part_pose(task.demo.part_order[0])
    arrays.update(load=load, obj_z=obj_z, mass=mass, obj_pos=np.asarray(pos0), obj_quat=np.asarray(quat0))
    np.savez(path, **arrays)
    return load_or_build_plan(task_dir, path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--plan", default=os.path.join(HERE, "plan.npz"))
    ap.add_argument("--method", default=METHOD)
    ap.add_argument("--cfg", default=None, help="JSON overrides of CFG")
    args = ap.parse_args()
    cfg = dict(CFG)
    if args.cfg:
        cfg.update(json.loads(args.cfg))

    import h2r_io
    task = h2r_io.load_task(args.task)
    sem = task.robot.semantics
    sides = list(task.hand_sides)
    time_s, wrist, fingers, extras = load_or_build_plan(args.task, args.plan)
    ref = Reference(time_s, wrist, fingers, extras)
    finger_names = {s: sem["hands"][s]["fingers"]["joints"] for s in ("left", "right")}
    wrist_names = {s: sem["hands"][s]["arm"]["joints"][0] for s in ("left", "right")}
    servos = {s: sem["pose_servos"][wrist_names[s]] for s in sides}

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = wire.receive(stream)
        names = hello["joint_names"]
        # Column offsets of each joint in robot_q (pose joints take 7 columns).
        offs, k = {}, 0
        for n, u in zip(names, hello["joint_units"]):
            offs[n] = k
            k += 7 if u == "pose_wxyz" else 1

        ctrls = {e["episode_id"]: Controller(ref, servos, sides, cfg) for e in hello["episodes"]}

        def targets(ctrl, t, robot_q, dt, obj=None, hinge=None):
            out = {}
            for s in ("left", "right"):
                if s in sides:
                    meas = None if robot_q is None else np.asarray(robot_q[offs[wrist_names[s]]:offs[wrist_names[s]] + 7])
                    pose, fing = ctrl.wrist_target(s, t, meas, dt, obj, hinge)
                else:  # unused hand: park it far away (not the case for this bimanual task)
                    pose, fing = np.array([0.0, 0.8 if s == "left" else -0.8, 1.3, 1, 0, 0, 0]), np.zeros(22)
                out[wrist_names[s]] = [float(v) for v in pose]
                for n, v in zip(finger_names[s], fing):
                    out[n] = float(v)
            return out

        def object_pose(f):
            b = (f.get("bodies") or {}).get(OBJECT_BODY)
            return None if b is None else np.asarray(b[:7], float)

        init = {e["episode_id"]: targets(ctrls[e["episode_id"]], 0.0, None, 0.0) for e in hello["episodes"]}
        controller = {"name": METHOD, "plan_sha256": sha256(args.plan), "cfg": cfg}
        wire.send(stream, wire.start_request(hello, method=args.method, controller=controller,
                                             initial_robot=init, control_dt_s=CONTROL_DT,
                                             bodies=[OBJECT_BODY]))
        frames = wire.receive(stream)
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                c = ctrls[f["episode_id"]]
                cmds[f["episode_id"]] = {"tick": f["tick"],
                                         "joint_targets": targets(c, f["time_s"] + CONTROL_DT, f["robot_q"], CONTROL_DT,
                                                                 object_pose(f), f["object_q"][0])}
            wire.send(stream, {"type": "step", "commands": cmds})
            frames = wire.receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} {f.get('detail', '')} tick {f['tick']}")


if __name__ == "__main__":
    main()
