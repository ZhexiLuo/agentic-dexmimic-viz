"""Offline plan: per-frame keypoint IK for both hands -> plan.npz (wrist carriage poses + finger joints at 30 Hz).

    python build_plan.py --task <task_dir> --output plan.npz
"""

import argparse
import json

import mujoco
import numpy as np
import h2r_io

from retarget_ik import solve_sequence, FINGERTIPS
from grip_schedule import schedule


def add_grip(task_dir, plan_path):
    """Recompute only the grip schedule of an existing plan."""
    task = h2r_io.load_task(task_dir)
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    z = dict(np.load(plan_path))
    for side in task.hand_sides:
        z[f"{side}_grip"], _ = schedule(model, task.demo, side)
    pos, quat = task.demo.part_pose(task.demo.part_order[0])
    z["object_root"] = np.concatenate([pos, quat], 1)
    np.savez(plan_path, **z)


def build(task_dir, output, log=print):
    task = h2r_io.load_task(task_dir)
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    out = {"time_s": np.asarray(task.demo.time_s)}
    meta = {}
    for side in task.hand_sides:
        W, F, E, names = solve_sequence(model, task.demo, side, log=log)
        out[f"{side}_wrist"] = W
        out[f"{side}_fingers"] = F
        out[f"{side}_ik_err"] = E
        meta[f"{side}_finger_names"] = names
        out[f"{side}_grip"], _ = schedule(model, task.demo, side)
        log(f"[plan] {side}: worst mean keypoint {E.mean(1).max()*100:.2f} cm, "
            f"worst mean fingertip {E[:, FINGERTIPS].mean(1).max()*100:.2f} cm")
    pos, quat = task.demo.part_pose(task.demo.part_order[0])
    out["object_root"] = np.concatenate([pos, quat], 1)          # reference pose of the object's free root body
    meta["object_root_body"] = "object_" + task.demo.part_order[0]
    out["meta"] = np.array(json.dumps(meta))
    np.savez(output, **out)
    return output


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--output", default="plan.npz")
    a = ap.parse_args()
    build(a.task, a.output)
