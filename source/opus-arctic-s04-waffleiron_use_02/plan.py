"""Build the 30 Hz plan: keypoint IK (retarget.py) plus grasp squeeze offsets (grasp.py, if present)."""
from pathlib import Path

import numpy as np


def build_plan(task_dir, out_path):
    import h2r_io
    import mujoco
    import retarget
    task = h2r_io.load_task(task_dir)
    model = mujoco.MjModel.from_xml_path(str(Path(task_dir) / "scene.xml"))
    r = retarget.retarget(task, model, task.hand_sides)
    plan = {f"{s}_{k}": v for s in r for k, v in r[s].items()}
    try:
        import grasp
    except ImportError:
        grasp = None
    if grasp is not None:
        plan.update(grasp.squeeze_offsets(task, model, plan))
    np.savez(out_path, **plan)
    return plan
