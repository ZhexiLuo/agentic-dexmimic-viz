"""h2r-bench controller client: contact-aware keypoint IK plan + closed-loop wrist/finger tracking.

    python main.py --socket /tmp/h2r_x.sock --task /path/to/task [--method contact-ik-track] [--replan]

The plan (plan.npz, produced by build_plan.py from the task's demo) is loaded from this directory; --replan regenerates
it from the task before connecting.
"""

import argparse
import copy
import hashlib
import json
import socket
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import h2r_io  # noqa: E402
from h2r_io.client import send, receive, start_request  # noqa: E402
from h2r_io.robot import joint_layout  # noqa: E402

import controller  # noqa: E402
import sim  # noqa: E402

METHOD = "contact-ik-track"


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--method", default=METHOD)
    ap.add_argument("--plan", default=str(HERE / "plan.npz"))
    ap.add_argument("--params", default=str(HERE / "params.json"))
    ap.add_argument("--replan", action="store_true")
    args = ap.parse_args()

    import mujoco
    task = h2r_io.load_task(args.task)
    params = copy.deepcopy(controller.DEFAULT_PARAMS)
    if Path(args.params).is_file():
        params.update(json.loads(Path(args.params).read_text()))
    if args.replan or not Path(args.plan).is_file():
        import build_plan
        build_plan.build(task, args.plan)
    plan = dict(np.load(args.plan, allow_pickle=True))
    model = mujoco.MjModel.from_xml_path(str(Path(args.task) / "scene.xml"))
    servos = task.robot.semantics["pose_servos"]
    inertia = {s: sim.carriage_inertia(model, s) for s in ("left", "right")}

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        layout = joint_layout({"joint_names": names, "joint_units": hello["joint_units"]})
        dt = params["dt"]

        def initial():
            pose = {}
            for s in ("left", "right"):
                pose[f"{s}_wrist_joint"] = [float(x) for x in plan[f"{s}_P"][0]] + [float(x) for x in plan[f"{s}_Q"][0]]
                for n, v in zip(plan["finger_names_" + s], plan[f"{s}_F"][0]):
                    pose[str(n)] = float(v)
            return pose

        init = initial()
        fb_objects = sorted({v[0] for v in params["obj_fb"].values()})
        bodies = [f"object_{n}" for n in fb_objects]
        print("observable bodies:", hello["observation"].get("bodies"), flush=True)
        trackers = {}
        for e in hello["episodes"]:
            trackers[e["episode_id"]] = {
                s: controller.HandTrack(s, plan, task.demo.time_s, servos[f"{s}_wrist_joint"], inertia[s][1],
                                        inertia[s][0], params) for s in ("left", "right")}
            for s, h in trackers[e["episode_id"]].items():
                if h.fb is not None:
                    pp, qq = task.demo.part_pose(h.fb[0])
                    h.set_object_reference(task.demo.time_s, pp, qq)
        ctrl_info = {"name": "contact-aware keypoint IK + closed-loop tracking",
                     "plan_sha256": file_sha(args.plan),
                     "params_sha256": file_sha(args.params) if Path(args.params).is_file() else None}
        send(stream, start_request(hello, method=args.method, controller=ctrl_info,
                                   initial_robot={e["episode_id"]: init for e in hello["episodes"]},
                                   control_dt_s=dt, bodies=bodies))
        frames = receive(stream)
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                t = f["time_s"]
                rq = np.asarray(f["robot_q"], float)
                targets = {}
                for s, h in trackers[f["episode_id"]].items():
                    wobs = rq[layout[f"{s}_wrist_joint"][0]]
                    ob = None
                    if h.fb is not None and f.get("bodies"):
                        ob = np.asarray(f["bodies"][f"object_{h.fb[0]}"][:7], float)
                    p, q, fq = h.targets(t, wrist_obs=wobs, obj_obs=ob)
                    targets[f"{s}_wrist_joint"] = [float(x) for x in p] + [float(x) for x in q / np.linalg.norm(q)]
                    for n, v in zip(h.fnames, fq):
                        targets[n] = float(v)
                cmds[f["episode_id"]] = {"tick": f["tick"], "joint_targets": targets}
            send(stream, {"type": "step", "commands": cmds})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} tick {f['tick']}")


if __name__ == "__main__":
    main()
