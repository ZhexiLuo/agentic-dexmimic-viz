"""Offline plan builder: task -> plan.npz (wrist poses and finger joints per reference frame).

    python build_plan.py --task <task dir> --output assets/plan.npz

Steps: (1) human MANO-21 keypoints in benchmark order from the demo, (2) wrist orientation initial guess per frame by
a Kabsch fit of the robot palm keypoints at the zero finger pose, (3) human fingertip-pad contacts with the notebook
parts -> pad targets pushed `depth` into the surface, (4) per-frame bounded least squares IK (keypoints + contact
targets), warm-started from the previous frame.
"""
import argparse
import os

import numpy as np
import mujoco

from contacts import human_contacts
from press import press_schedule, object_center_local
from retarget import (MANO_KEYPOINT_INDICES, HandModel, contact_targets, evaluate_errors, retarget_contact)

PALM = [0, 1, 5, 9, 13, 17]   # wrist, thumb MC, index/middle/ring/pinky proximal keypoints


def wrist_orientation_guess(model, ref):
    """Per-frame wxyz of the wrist frame from a Kabsch fit of palm keypoints (robot zero pose -> human)."""
    data = mujoco.MjData(model)
    out = {}
    for side, kp in ref.items():
        hand = HandModel(model, side)
        data.qpos[hand.qadr:hand.qadr + 7] = [0, 0, 0, 1, 0, 0, 0]
        data.qpos[hand.finger_q] = np.clip(0.0, hand.lo, hand.hi)
        mujoco.mj_kinematics(model, data)
        local = data.xpos[hand.bodies][PALM]
        local = local - local[0]
        quats = np.zeros((len(kp), 4))
        for t in range(len(kp)):
            h = kp[t][PALM] - kp[t][PALM][0]
            a, b = local - local.mean(0), h - h.mean(0)
            u, _, vt = np.linalg.svd(a.T @ b)
            dfix = np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))])
            rot = vt.T @ dfix @ u.T
            q = np.empty(4)
            mujoco.mju_mat2Quat(q, rot.ravel())
            if t and np.dot(q, quats[t - 1]) < 0:
                q = -q
            quats[t] = q
        out[side] = quats
    return out


def build(task_dir, depth=0.008, radius=0.025, contact_weight=6.0, support_shift=0.0, support_window=(38, 80)):
    import h2r_io
    task = h2r_io.load_task(task_dir)
    demo = task.demo
    model = mujoco.MjModel.from_xml_path(os.path.join(task_dir, "scene.xml"))
    sides = tuple(task.hand_sides)
    ref = {s: demo.hands[s].joints_m[:, list(MANO_KEYPOINT_INDICES)] for s in sides}
    wq = wrist_orientation_guess(model, ref)
    contacts = human_contacts(model, demo, sides, radius=radius)
    poses = {p: demo.part_pose(p) for p in demo.part_order}
    com = model.body_ipos[model.body("object_bottom").id].copy()
    targets = {s: contact_targets(contacts[s], poses, depth=depth, radius=radius, support_shift=support_shift,
                                  support_window=support_window, com_local=com) for s in sides}
    sol = retarget_contact(model, ref, wq, sides, targets, contact_weight=contact_weight)
    errors = evaluate_errors(model, sides, sol, ref)
    for s in sides:
        print(f"{s}: kinematic keypoint error max {errors[s][0].max():.4f} m, fingertip max {errors[s][1].max():.4f} m")
    arrays = {"time_s": np.asarray(demo.time_s)}
    for s in sides:
        arrays[f"{s}_wrist"], arrays[f"{s}_fingers"] = sol[s][0], sol[s][1]
        arrays[f"{s}_finger_names"] = np.array(sol[s][2])
    add_press(model, demo, sides, arrays)
    return arrays


def add_press(model, demo, sides, arrays):
    poses = {p: demo.part_pose(p) for p in demo.part_order}
    hinge = demo.objects[demo.part_order[0]].joints[0].position_rad
    arrays.update(press_schedule(model, arrays, poses, hinge, sides))
    arrays["obj_pos"], arrays["obj_quat"] = poses[demo.part_order[0]]
    arrays["obj_center_local"] = object_center_local(model)
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--depth", type=float, default=0.008)
    parser.add_argument("--radius", type=float, default=0.025)
    parser.add_argument("--contact-weight", type=float, default=6.0)
    parser.add_argument("--support-shift", type=float, default=0.0)
    parser.add_argument("--support-window", type=int, nargs=2, default=(38, 80))
    parser.add_argument("--press-only", action="store_true", help="Recompute only the press schedule of --output")
    args = parser.parse_args()
    if args.press_only:
        import h2r_io
        task = h2r_io.load_task(args.task)
        model = mujoco.MjModel.from_xml_path(os.path.join(args.task, "scene.xml"))
        arrays = add_press(model, task.demo, tuple(task.hand_sides), dict(np.load(args.output)))
    else:
        arrays = build(args.task, args.depth, args.radius, args.contact_weight, args.support_shift,
                       tuple(args.support_window))
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    np.savez(args.output, **arrays)


if __name__ == "__main__":
    main()
