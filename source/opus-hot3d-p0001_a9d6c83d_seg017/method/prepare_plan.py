"""Offline plan preparation: keypoint IK of the human hands onto the robot hands, then an optional contact squeeze.

    h2r-python prepare_plan.py --task /path/to/task --output method/shapa_retarget/data [--squeeze]

Reads the task package (demo + robot + scene) through h2r_io, solves per-frame hand IK against the 21 benchmark
MANO keypoints, writes `plan_<side>.pkl` (wrist world pose + 22 finger joints per 30 Hz frame), `servo.json` (wrist
pose-servo gains) and `object_plan.pkl` (the object reference used by the runtime object-feedback term).
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

import h2r_io
from shapa_retarget.grasp import FINGERS, FLEX
from shapa_retarget.retarget import KEYPOINT_BODIES, human_keypoints, solve_hand


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--squeeze", action="store_true", help="apply the contact-depth squeeze (search)")
    parser.add_argument("--depth", type=float, default=-0.003)
    parser.add_argument("--schedule-curl", type=float, default=None,
                        help="constant squeeze (rad of flexion) gated by a contact schedule instead of the search")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    task = h2r_io.load_task(args.task)
    p, q = task.demo.part_pose(task.demo.part_order[0])
    (output / "servo.json").write_text(json.dumps(task.robot.semantics["pose_servos"], indent=1))
    with open(output / "object_plan.pkl", "wb") as handle:
        pickle.dump({"time_s": np.asarray(task.demo.time_s), "pos": p, "quat": q}, handle)

    schedules = {"left": (0, 20, 115, 130), "right": (100, 120, 153, 153)}
    for side in task.hand_sides:
        solution = solve_hand(task.scene_xml, task.demo, side)
        fingers = solution["fingers"]
        if args.schedule_curl is not None:
            order = {name: i for i, name in enumerate(solution["finger_joints"])}
            out = solution["fingers"].copy()
            frames = np.arange(len(out))
            a0, a1, b0, b1 = schedules[side]
            scale = np.clip((frames - a0) / max(a1 - a0, 1), 0, 1) * np.clip((b1 - frames) / max(b1 - b0, 1), 0, 1)
            for f in FINGERS:
                for joint, weight in FLEX[f].items():
                    column = order[f"{side}_{joint}"]
                    out[:, column] += args.schedule_curl * weight * scale
            fingers = out
        elif args.squeeze:
            from shapa_retarget.closure import ClosureOptimizer
            from shapa_retarget.squeeze import solve as squeeze_solve

            opt = ClosureOptimizer(task.scene_xml, side, solution["finger_joints"],
                                   [f"{side}_{b}" for f in FINGERS for b in KEYPOINT_BODIES[f]])
            fingers = squeeze_solve(opt, side, solution, p, q, human_keypoints(task.demo, side), depth=args.depth)
        for key in ("errs",):
            solution.pop(key, None)
        solution["fingers"] = fingers
        with open(output / f"plan_{side}.pkl", "wb") as handle:
            pickle.dump(solution, handle)
        print(f"{side}: wrote {output / f'plan_{side}.pkl'}")


if __name__ == "__main__":
    main()
