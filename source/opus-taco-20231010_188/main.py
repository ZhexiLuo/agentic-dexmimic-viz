"""h2r-bench controller: keypoint-IK retargeting with pose-servo feedforward, contact-driven grasp closure and
optional object-pose feedback on the grasping wrist.

    python main.py --socket /tmp/h2r.sock --task /path/to/task [--method kpik-ff-grasp]
"""
import argparse
import hashlib
import pathlib
import socket
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import h2r_io  # noqa: E402
from h2r_io import client  # noqa: E402

import plan as planlib  # noqa: E402
import kpik  # noqa: E402

METHOD = "kpik-ff-grasp"
CONTROL_TICKS = 5  # 60 Hz control at the 300 Hz physics step


def source_sha256():
    h = hashlib.sha256()
    for name in ("kpik.py", "plan.py", "main.py"):
        h.update((HERE / name).read_bytes())
    return h.hexdigest()


def build_controller(task, args):
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    sem = task.robot.semantics
    ik = {s: kpik.retarget(model, task.demo, s, sem["hands"][s]["fingers"]["joints"]) for s in task.hand_sides}
    return planlib.Controller(task, model, ik, depth=args.depth, contact_dist=args.contact_dist,
                              min_fingers=args.min_fingers, clearance=args.clearance, reach=args.reach,
                              lead=args.lead, exclude=args.exclude, k_pos=args.k_pos, k_rot=args.k_rot,
                              max_pos=args.max_pos, max_rot_deg=args.max_rot_deg, fb_sides=args.fb_sides,
                              surface_rel=args.surface_rel)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--socket", required=True, help="Socket of h2r-bench evaluate-server")
    ap.add_argument("--task", required=True, help="Task directory (read only)")
    ap.add_argument("--method", default=METHOD)
    ap.add_argument("--depth", type=float, default=0.005, help="Squeeze depth (m) of grasping fingers")
    ap.add_argument("--surface-rel", type=int, default=1, help="Squeeze relative to the surface (remove IK penetration)")
    ap.add_argument("--contact-dist", type=float, default=0.006, help="Finger-object distance counted as contact")
    ap.add_argument("--min-fingers", type=int, default=3, help="Fingers in contact that make a grasp frame")
    ap.add_argument("--clearance", type=float, default=0.015, help="Clearance of non-grasping fingers from objects")
    ap.add_argument("--reach", type=float, default=0.03, help="Fingers within this distance close during a grasp")
    ap.add_argument("--lead", type=int, default=2, help="Frames to start closing before the grasp")
    ap.add_argument("--exclude", default="", help="side:object pairs never grasped, e.g. left:tool")
    ap.add_argument("--k-pos", type=float, default=0.0, help="Object position feedback gain on the grasping wrist")
    ap.add_argument("--k-rot", type=float, default=0.0, help="Object rotation feedback gain on the grasping wrist")
    ap.add_argument("--max-pos", type=float, default=0.02)
    ap.add_argument("--max-rot-deg", type=float, default=15.0)
    ap.add_argument("--fb-sides", default="left,right")
    args = ap.parse_args()

    task = h2r_io.load_task(args.task)
    ctrl = build_controller(task, args)  # all planning happens before connecting
    sem = task.robot.semantics
    feedback = args.k_pos > 0 or args.k_rot > 0

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = client.receive(stream)
        names = hello["joint_names"]
        ranges = dict(zip(names, hello["ctrl_range"]))
        limited = dict(zip(names, hello["ctrl_limited"]))
        readable = set(hello.get("observation", {}).get("bodies", []))
        bodies = [b for b in ctrl.root_bodies.values() if b in readable] if feedback else []
        body_to_object = {b: n for n, b in ctrl.root_bodies.items()}

        def named(per_side):
            out = {}
            for s, (pose, q) in per_side.items():
                out[sem["hands"][s]["arm"]["joints"][0]] = [float(v) for v in pose]
                for n, v in zip(sem["hands"][s]["fingers"]["joints"], q):
                    lo, hi = ranges[n]
                    out[n] = float(np.clip(v, lo, hi)) if limited[n] else float(v)
            for n in names:  # every joint is driven for this bimanual task; keep any other one at rest
                out.setdefault(n, 0.0)
            return out

        dt = CONTROL_TICKS * hello["dt_s"]
        init = named(ctrl.initial())
        controller = {"name": "main.py", "source_sha256": source_sha256(),
                      "settings": {k: v for k, v in vars(args).items() if k not in ("socket", "task")}}
        client.send(stream, client.start_request(
            hello, method=args.method, controller=controller, bodies=bodies,
            initial_robot={e["episode_id"]: init for e in hello["episodes"]}, control_dt_s=dt))
        frames = client.receive(stream)
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                obs = {body_to_object[b]: (np.asarray(v[:3]), np.asarray(v[3:7]))
                       for b, v in (f.get("bodies") or {}).items() if b in body_to_object}
                cmds[f["episode_id"]] = {"tick": f["tick"],
                                         "joint_targets": named(ctrl.targets(f["time_s"] + dt, obs or None))}
            client.send(stream, {"type": "step", "commands": cmds})
            frames = client.receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} tick {f['tick']} {f.get('detail') or ''}")


if __name__ == "__main__":
    main()
