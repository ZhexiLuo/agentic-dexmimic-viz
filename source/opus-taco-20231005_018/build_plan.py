"""Build plan.npz from a task: keypoint IK -> per-finger contact refinement -> squeeze (closing) directions.

    python build_plan.py --task /path/to/task [--output plan.npz] [--cfg '{"depth": 0.004}']
"""

import argparse
import json
from pathlib import Path

import numpy as np
import mujoco

import ik
import plan


def build(task, output, cfg=None, log=print):
    cfg = {**plan.DEFAULT_CFG, **(cfg or {})}
    m = mujoco.MjModel.from_xml_path(str(Path(task.path) / "scene.xml"))
    names = list(task.demo.part_order)
    out = {}
    for side in task.hand_sides:
        P, Q, F, fn = ik.solve_sequence(m, task.demo, side, log=log)          # 1. keypoint IK
        F2, flag = plan.refine_fingers(m, task.demo, side, names, (P, Q, F), cfg, log)   # 2. contact refinement
        flag_c, which, _ = plan.human_contacts(m, task.demo, side, names, cfg["contact_dist"])
        close = plan.cartesian_closing(m, task.demo, side, names, P, Q, F2, flag_c, which)  # 3. squeeze dirs
        out.update({f"{side}_P": P, f"{side}_Q": Q, f"{side}_F": F2, f"{side}_contact": flag,
                    f"{side}_close": close, f"finger_names_{side}": np.array(fn)})
    np.savez(output, **out)
    return out


if __name__ == "__main__":
    import h2r_io
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--output", default=str(Path(__file__).resolve().parent / "plan.npz"))
    ap.add_argument("--cfg", default="{}")
    a = ap.parse_args()
    build(h2r_io.load_task(a.task), a.output, json.loads(a.cfg))
