"""Entry point: keypoint-IK retargeting plan + closed-loop feedforward wrist tracking controller.

    python main.py --task <task dir> --socket /tmp/h2r_x.sock [--method NAME] [--plan plan.npz]

The plan is computed from the task's human reference at startup (a few seconds) unless --plan is given.
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import h2r_io  # noqa: E402
import mujoco  # noqa: E402

from retarget import retarget, ObjectSurface, smooth_plan  # noqa: E402
from controller import run  # noqa: E402
from grip import make_grip  # noqa: E402

METHOD = "kpik-ffwrist"
# The benchmark correspondence (conf/evaluation/hands/sharpa_wave/correspondence.yaml): MANO axes in wrist frame.
MANO_AXES = {"right": [[0, -1, 0], [0, 0, 1], [-1, 0, 0]], "left": [[0, -1, 0], [0, 0, -1], [1, 0, 0]]}

# Controller parameters. mass / inertia: carriage + hand (kg, kg m^2) for the wrist servo feedforward.
# grip_*: extra flexion (rad) of the right-hand fingers while it holds the jug handle (window in seconds).
PARAMS = dict(control_dt=0.01, lead_s=0.0, finger_lead_s=0.03, mass=3.25, inertia=0.2, obs_lag_s=0.017,
              ki_p=6.0, ki_r=3.0, int_max_p=0.04, int_max_r=0.3, int_start_s=0.0,
              grip_gain={"right": 0.5}, grip_window={"right": [0.93, 3.9]})


# Plan settings: which object each hand manipulates in this task (from the reference contact analysis), the pad
# penetration depth and contact gain of the IK, and the optional clearance margin.
# gain=0 disables the pad-penetration term (it made the plan jittery); the contact schedule is still computed and
# stored. smooth: Gaussian temporal smoothing (frames) of the plan.
PLAN = dict(parts={"right": "tool", "left": "target"}, depth=0.012, gain=0.0, margin=0.0, clear_gain=10.0,
            smooth=1.5)


def object_surface(task, part):
    import trimesh
    mesh = trimesh.load(os.path.join(str(task.demo.path), "meshes", f"{part}_visual.obj"), force="mesh")
    return ObjectSurface(mesh.vertices, mesh.vertex_normals)


def build_plan(task, cfg=PLAN):
    model = mujoco.MjModel.from_xml_path(os.path.join(str(task.path), "scene.xml"))
    out = {}
    for s in task.hand_sides:
        part = cfg["parts"][s]
        geoms = [g for g in range(model.ngeom) if model.body(model.geom_bodyid[g]).name == f"object_{part}"
                 and model.geom_contype[g] + model.geom_conaffinity[g] > 0]
        contact = dict(part=part, surface=object_surface(task, part), depth=cfg["depth"], gain=cfg["gain"],
                       margin=cfg["margin"], clear_gain=cfg["clear_gain"], joint=f"object_{part}_free", geoms=geoms)
        r = retarget(model, task.demo, s, MANO_AXES[s], contact=contact)
        for k, v in r.items():
            out[f"{s}_{k}"] = np.array(v)
    return smooth_plan(out, task.hand_sides, cfg["smooth"])


def file_sha256(paths):
    h = hashlib.sha256()
    for p in paths:
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--method", default=METHOD)
    ap.add_argument("--plan", default=None, help="Optional precomputed plan .npz (else computed from the task)")
    ap.add_argument("--save-plan", default=None)
    ap.add_argument("--params", default=None, help="Optional JSON overriding controller parameters")
    args = ap.parse_args()
    task = h2r_io.load_task(args.task)
    plan = dict(np.load(args.plan)) if args.plan else build_plan(task)
    if args.save_plan:
        np.savez(args.save_plan, **plan)
    params = dict(PARAMS)
    if args.params:
        params.update(json.loads(open(args.params).read()) if os.path.exists(args.params) else json.loads(args.params))
    params["grip"] = make_grip(task, plan, params)
    src = [os.path.join(HERE, f) for f in ("retarget.py", "grip.py", "controller.py", "main.py")]
    params["controller"] = {"name": args.method, "source_sha256": file_sha256(src),
                            "params": {k: v for k, v in params.items() if k not in ("grip", "controller")}}
    for line in run(args.socket, task, plan, params, args.method):
        print("episode", line)


if __name__ == "__main__":
    main()
