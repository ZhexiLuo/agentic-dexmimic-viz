"""Local nominal-physics rollout of the policy with approximate benchmark errors (development tool)."""

import sys
import time

import numpy as np
import mujoco
import h2r_io

from plan import load_reference, load_model
from policy import build_plan, Policy
from localsim import LocalSim
from retarget_ik import HandIK, quat_to_mat


def rot_err_deg(q1, q2):
    d = abs(float(np.dot(q1, q2))) / (np.linalg.norm(q1) * np.linalg.norm(q2))
    return np.degrees(2 * np.arccos(min(1.0, d)))


def run(task_dir, plan=None, until=None, log=print, verbose=30):
    task = h2r_io.load_task(task_dir)
    model = load_model(task)
    ref = load_reference(task)
    if plan is None:
        plan = build_plan(task, log=log)
    dt = model.opt.timestep
    steps = 5
    pol = Policy(task, plan, task.robot.semantics["joint_names"], steps * dt)
    sim = LocalSim(model, task)
    sim.reset(pol.initial(), task.initial_object_state)
    iks = {s: HandIK(model, s, task.robot.semantics["hands"][s]["fingers"]["joints"],
                     task.robot.semantics["hands"][s]["wrist_body"]) for s in ("left", "right")}
    T = len(ref["time_s"]) if until is None else until
    res = []
    t0 = time.time()
    for k in range(T):
        tick = k * 10
        row = [k]
        for part in task.demo.part_order:
            p = sim.body_pose(f"object_{part}")
            row += [np.linalg.norm(p[:3] - ref[f"obj_{part}_pos"][k]) * 100, rot_err_deg(p[3:], ref[f"obj_{part}_quat"][k])]
        for s in ("left", "right"):
            kp = iks[s].keypoints(sim.d.qpos)
            e = np.linalg.norm(kp - ref[f"hand_{s}_keypoints_m"][k], axis=1)
            row += [e.mean() * 100, e[[4, 8, 12, 16, 20]].mean() * 100]
        res.append(row)
        if verbose and k % verbose == 0:
            log(" ".join(f"{x:6.1f}" for x in row))
        if k == T - 1:
            break
        for _ in range(10 // steps):
            pol.observe(0, sim.body_pose("right_hand_C_MC"), sim.body_pose("object_o02_0030_00002"))
            sim.set_targets(pol.targets(sim.d.time, 0))
            sim.step(steps)
    res = np.array(res)
    log(f"[local] {time.time()-t0:.1f}s  max: bowl pos {res[:,1].max():.1f}cm rot {res[:,2].max():.1f}deg | "
        f"spoon pos {res[:,3].max():.1f}cm rot {res[:,4].max():.1f}deg | L kp {res[:,5].max():.1f} tip {res[:,6].max():.1f}"
        f" | R kp {res[:,7].max():.1f} tip {res[:,8].max():.1f}")
    return res


if __name__ == "__main__":
    until = int(sys.argv[2]) if len(sys.argv) > 2 else None
    run(sys.argv[1], until=until)
