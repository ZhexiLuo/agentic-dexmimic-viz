"""Build the deployed plan: contact-aware IK plan + sim-in-the-loop CEM residual optimisation -> assets/plan.npz.

    python build_plan.py --task /path/to/task [--frames N] [--out assets/plan.npz] [--robust]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import h2r_io  # noqa: E402
from controller import Plan, PARK_RIGHT, IK_PARAMS  # noqa: E402
from optimize import Optimizer  # noqa: E402


def base_plan(task, params):
    plan = Plan(task, **params)
    m = plan.m
    q = plan.q_init.copy()
    Q = np.zeros((plan.T, m.nq)); Q[0] = q
    for j in range(1, plan.T):
        q = plan.solve(q, j, plan.obj_p[j], plan.obj_R[j], iters=15)
        Q[j] = q
    fj = [j for j in range(m.njnt) if m.joint(j).name.startswith("left_") and m.jnt_type[j] == 3]
    fq = m.jnt_qposadr[fj]
    wq = m.joint("left_wrist_joint").qposadr[0]
    return plan, Q, Q[:, fq], Q[:, wq:wq + 7]


def perturbed_models(task, robust):
    base = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    models = [base]
    for fr, mm, lag in robust:
        m = mujoco.MjModel.from_xml_path(str(task.scene_xml))
        # hand-object friction: MuJoCo takes the max of the pair, so scale the hand and object geoms together
        for g in range(m.ngeom):
            b = m.body(m.geom_bodyid[g]).name
            if b.startswith("left_") or b == "object_prism":
                m.geom_friction[g, 0] *= fr
        ob = m.body("object_prism").id
        m.body_mass[ob] *= mm; m.body_inertia[ob] *= mm
        models.append((m, int(lag)))
    return models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--out", default=os.path.join(HERE, "assets", "plan.npz"))
    ap.add_argument("--robust", default="[]", help='JSON list of [friction_mult, mass_mult, action_lag_steps] extra models')
    ap.add_argument("--opt", default="{}", help="JSON kwargs for Optimizer")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    task = h2r_io.load_task(args.task)
    t0 = time.time()
    plan, Q, F, Wp = base_plan(task, IK_PARAMS)
    print(f"base plan {time.time()-t0:.0f}s", flush=True)
    q0 = plan.q_init.copy()
    m = plan.m
    rq = m.joint("right_wrist_joint").qposadr[0]
    q0[rq:rq + 7] = PARK_RIGHT
    oq = m.joint("object_prism_free").qposadr[0]
    q0[oq:oq + 7] = task.initial_object_state["object_roots"]["prism"]
    models = perturbed_models(task, json.loads(args.robust))
    opt = Optimizer(task, F, Wp, PARK_RIGHT, models, seed=args.seed, **json.loads(args.opt))
    U, log = opt.run(q0, n_frames=args.frames)
    Fo, Wo = opt.targets(U)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, fingers=Fo, wrist=Wo, q_init=opt.q_start, U=U, base_fingers=F, base_wrist=Wp,
             knot_frames=opt.K, log=log)
    print(f"saved {args.out} total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
