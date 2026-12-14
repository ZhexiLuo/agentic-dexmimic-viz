"""Precompute the retargeting plan of one task: wrist pose targets and finger joint targets per reference frame."""

import argparse
import json
import time

import numpy as np

import h2r_io
from kinematics import HandModel, IKSolver, reference_keypoints, reference_wrist_poses


def object_vertices(task):
    """Visual mesh vertices of the target in its part frame (dense surface samples)."""
    import mujoco
    from scipy.spatial.transform import Rotation as R

    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    geom = model.geom("target_visual")
    mesh = int(geom.dataid[0])
    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    local = model.mesh_vert[start:start + count].astype(float)
    rotation = R.from_quat(model.geom_quat[geom.id], scalar_first=True).as_matrix()
    return local @ rotation.T + model.geom_pos[geom.id]


def penetrating_targets(targets, object_pose, vertices, depth, near):
    """Move each fingertip target that is within `near` of the object to `depth` inside its surface."""
    from scipy.spatial.transform import Rotation as R

    rotation = R.from_quat(object_pose[3:], scalar_first=True).as_matrix()
    world = vertices @ rotation.T + object_pose[:3]
    center = world.mean(axis=0)
    out = targets.copy()
    moved = []
    for k in (3, 7, 11, 15, 19):
        tip = targets[k]
        distances = np.linalg.norm(world - tip, axis=1)
        j = int(np.argmin(distances))
        if distances[j] > near:
            continue
        surface = world[j]
        direction = surface - tip
        if np.linalg.norm(direction) < 1e-4:
            direction = center - tip
        direction /= np.linalg.norm(direction)
        out[k] = surface + depth * direction
        moved.append(k)
    return out, moved


def build(task_path, sides=("left", "right"), verbose=True, depth=0.0, near=0.03):
    """depth: one value for both hands or a {side: depth} mapping (m)."""
    depths = depth if isinstance(depth, dict) else {side: depth for side in sides}
    task = h2r_io.load_task(task_path)
    hand = HandModel(task.scene_xml)
    demo = task.demo
    n = len(demo.time_s)
    vertices = object_vertices(task) if any(depths.values()) else None
    position, quaternion = demo.part_pose(demo.part_order[0])
    object_poses = np.concatenate([position, quaternion], axis=1)
    plan = {"time_s": np.asarray(demo.time_s, dtype=float)}
    stats = {}
    for side in sides:
        targets = reference_keypoints(demo, side)          # (T, 21, 3)
        wrist = reference_wrist_poses(demo, side)          # (T, 7)
        ik = IKSolver(hand, side)
        q = np.zeros(len(hand.finger_qpos[side]))
        qs = np.zeros((n, len(q)))
        errs = np.zeros((n, 20))
        start = time.time()
        for t in range(n):
            hand.set_qpos(side, wrist[t], q)
            goal = targets[t, 1:]
            if depths.get(side):
                goal, _ = penetrating_targets(goal, object_poses[t], vertices, depths[side], near)
            q = ik.solve(goal, q)
            qs[t] = q
            errs[t] = np.linalg.norm(hand.keypoints(side) - targets[t, 1:], axis=1)
        plan[f"wrist_{side}"] = wrist
        plan[f"fingers_{side}"] = qs
        plan[f"finger_names_{side}"] = np.array(hand.finger_names[side])
        stats[side] = {
            "seconds": round(time.time() - start, 2),
            "keypoint_error_cm_mean": float(100 * errs.mean()),
            "keypoint_error_cm_max": float(100 * errs.max()),
            "frame_mean_cm_max": float(100 * errs.mean(axis=1).max()),
            "frame_mean_cm_mean": float(100 * errs.mean(axis=1).mean()),
            "tip_error_cm_mean": float(100 * errs[:, [3, 7, 11, 15, 19]].mean()),
            "tip_error_cm_max": float(100 * errs[:, [3, 7, 11, 15, 19]].max()),
            "finger_names": hand.finger_names[side],
            "fingers_at_low_limit_pct": float(100 * (np.abs(qs - hand.finger_lo[side]) < 1e-6).mean()),
            "fingers_at_high_limit_pct": float(100 * (np.abs(qs - hand.finger_hi[side]) < 1e-6).mean()),
        }
        if verbose:
            print(side, json.dumps(stats[side], indent=1)[:1200])
    return plan, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--depth-left", type=float, default=0.0, help="left fingertip target depth inside the object (m)")
    parser.add_argument("--depth-right", type=float, default=0.01, help="right fingertip target depth inside the object (m)")
    parser.add_argument("--near", type=float, default=0.03, help="fingertips closer than this are pushed in (m)")
    args = parser.parse_args()
    plan, stats = build(args.task, depth={"left": args.depth_left, "right": args.depth_right}, near=args.near)
    np.savez_compressed(args.output, **plan)
    with open(args.output.replace(".npz", "_stats.json"), "w") as stream:
        json.dump(stats, stream, indent=2)
    print("wrote", args.output)


if __name__ == "__main__":
    main()
