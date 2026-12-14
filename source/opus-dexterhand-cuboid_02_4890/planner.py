"""Builds the controller plan from a task: kinematic retargeting (retarget.py)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import retarget as rt  # noqa: E402


def build_plan(task_dir, out_path, iters=15):
    import h2r_io
    task = h2r_io.load_task(task_dir)
    wp, wr, kp, tips = rt.human_targets(task, "left")
    hm = rt.HandModel(Path(task_dir) / "scene.xml", "left")
    P, Q, F, E = rt.solve_sequence(hm, wp, wr, kp, tips, iters=iters)
    np.savez(out_path, wpos=P, wquat=Q, fq=F, err=E, finger_names=np.array(hm.finger_names))
    print(f"plan: keypoint err mean {E[:, 0].mean():.4f} m, tip err mean {E[:, 1].mean():.4f} m", flush=True)
    return out_path


if __name__ == "__main__":
    build_plan(sys.argv[1], sys.argv[2])
