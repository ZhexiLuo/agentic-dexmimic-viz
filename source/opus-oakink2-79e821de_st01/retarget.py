"""Offline retargeting: build the 30 Hz plan (per hand wrist pose + 22 finger joints) for one task.

    python retarget.py --spec <metric-spec-dir> --task <task-dir> --output data/plan.npz

The metric specification already holds the 21 hand keypoints of the human reference per hand on the scoring
grid, resampled from the demo. Each frame is solved independently with the previous frame as the warm start, so
the plan follows the template instead of jumping between equivalent IK branches.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ik import Kinematics, solve_hand  # noqa: E402

# Columns of the bench's per-hand wrist axes-in-wrist-frame matrix, i.e. how the flat mean MANO hand maps onto
# this hand's zero pose (conf/evaluation/hands/sharpa_wave/correspondence.yaml).
MANO_AXES = {"left": np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]]),
             "right": np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])}


def build(spec_dir, task_dir, output, tip_weight=1.8):
    grid = np.load(os.path.join(spec_dir, "grid_reference.npz"))
    spec = json.load(open(os.path.join(spec_dir, "metric_spec.json")))
    kinematics = Kinematics(os.path.join(task_dir, "scene.xml"))
    count = len(grid["time_s"])
    plan = {"time_s": grid["time_s"]}
    for side in ("left", "right"):
        target = grid[f"hand_{side}_keypoints_m"]
        position = grid[f"human_{side}_wrist_position_m"]
        quaternion = grid[f"human_{side}_wrist_wxyz"]
        joints = np.zeros(22)
        rotation = Rotation.from_quat(quaternion[0], scalar_first=True) * Rotation.from_matrix(MANO_AXES[side].T)
        wrist = np.r_[position[0], rotation.as_quat(scalar_first=True)]
        wrists, joint_trajectory, errors = np.zeros((count, 7)), np.zeros((count, 22)), np.zeros((count, 21))
        for index in range(count):
            result = solve_hand(kinematics, side, target[index], joints, wrist, tip_weight=tip_weight)
            joints, wrist = result["joints"], result["wrist"]
            wrists[index], joint_trajectory[index], errors[index] = wrist, joints, result["error"]
        plan[f"{side}_wrist"] = wrists
        plan[f"{side}_joints"] = joint_trajectory
        plan[f"{side}_joint_names"] = np.array(kinematics.finger_names[side])
        tips = errors[:, [4, 8, 12, 16, 20]].mean(axis=1)
        print(f"{side}: keypoint mean {errors.mean():.4f} m, worst frame {errors.mean(axis=1).max():.4f} m, "
              f"fingertip mean {tips.mean():.4f} m, worst frame {tips.max():.4f} m", flush=True)
    plan["object_reference_names"] = np.array(spec["parts"])
    for index, name in enumerate(spec["parts"]):
        plan[f"object_reference_{name}"] = grid["poses"][:, index, :]
    np.savez(output, **plan)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spec", required=True, help="prepared metric specification of the task")
    parser.add_argument("--task", required=True, help="task package with scene.xml")
    parser.add_argument("--output", default="data/plan.npz")
    parser.add_argument("--tip-weight", type=float, default=1.8)
    args = parser.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    print("wrote", build(args.spec, args.task, args.output, args.tip_weight))


if __name__ == "__main__":
    main()
