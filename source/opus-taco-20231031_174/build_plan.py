"""Retarget an h2r task's MANO reference into the controller plan used by main.py.

Usage:  python build_plan.py --task /path/to/task_dir --output plan/plan.npz
Needs numpy, scipy, mujoco and h2r-io; the online controller does not.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp

from retarget import build, kin

CONTROL_HZ = 100.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", default="plan/plan.npz")
    parser.add_argument("--tip-weight", type=float, default=1.6)
    parser.add_argument("--floor-z", type=float, default=0.7575)
    args = parser.parse_args()

    import h2r_io
    import mujoco

    task = h2r_io.load_task(args.task)
    model = mujoco.MjModel.from_xml_path(str(Path(task.path) / "scene.xml"))
    w_key = (0.5, 1.2, 1.6, args.tip_weight)
    traj = build.retarget(task, model, floor_z=args.floor_z, w_key=w_key)
    horizon = float(task.duration_s)
    times = np.arange(0.0, horizon + 1e-9, 1.0 / CONTROL_HZ)
    arrays = {"control_times": times, "time_s": task.demo.time_s.copy()}
    diagnostics = {"task_id": task.task_id, "hands": list(task.hand_sides), "control_hz": CONTROL_HZ,
                   "tip_weight": args.tip_weight, "floor_z": args.floor_z, "hands_data": {}}
    for side, rec in traj.items():
        src = rec["time_s"]
        t = np.clip(times, src[0], src[-1])
        w = rec["wrist"]
        pos = np.column_stack([CubicSpline(src, w[:, i])(t) for i in range(3)])
        vel = np.column_stack([CubicSpline(src, w[:, i]).derivative()(t) for i in range(3)])
        spline = Slerp(src, Rotation.from_quat(w[:, 3:], scalar_first=True))
        rot = spline(t)
        # world angular velocity of the reference wrist
        dt = 1.0 / CONTROL_HZ
        r_next, r_prev = spline(np.clip(t + dt, src[0], src[-1])), spline(np.clip(t - dt, src[0], src[-1]))
        omega = (r_next * r_prev.inv()).as_rotvec() / (2 * dt)
        fingers = np.column_stack([CubicSpline(src, rec["fingers"][:, j])(t) for j in range(rec["fingers"].shape[1])])
        arrays[f"{side}_wrist"] = np.column_stack([pos, rot.as_quat(scalar_first=True)])
        arrays[f"{side}_twist"] = np.column_stack([vel, omega])
        arrays[f"{side}_fingers"] = fingers
        arrays[f"{side}_joint_names"] = np.array(rec["joint_names"])
        diagnostics["hands_data"][side] = {
            "keypoint_error_cm_mean": float(rec["keypoint_error_cm"].mean()),
            "keypoint_error_cm_max": float(rec["keypoint_error_cm"].max()),
            "tip_error_cm_mean": float(rec["tip_error_cm"].mean()),
            "tip_error_cm_max": float(rec["tip_error_cm"].max())}
    arrays["metadata"] = np.array(json.dumps(diagnostics))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez(Path(args.output), **arrays)
    print(json.dumps(diagnostics, indent=1))


if __name__ == "__main__":
    main()
