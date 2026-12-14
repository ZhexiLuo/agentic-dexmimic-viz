"""Build plan.npz: kinematic retargeting (retarget.py) plus the reference object poses, from the task and metric spec."""
import argparse
from pathlib import Path

import numpy as np

from retarget import retarget

ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True)
ap.add_argument("--spec", required=True, help="metric spec directory prepared by h2r-bench prepare-metrics")
ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "plan.npz"))
a = ap.parse_args()
grid = Path(a.spec) / "grid_reference.npz"
r = retarget(Path(a.task) / "scene.xml", grid)
r["obj_pose"] = np.load(grid)["poses"][:, 0]
print("kinematic keypoint error mean %.4f m, fingertip %.4f m" % (r["kp_err"][:, 0].mean(), r["kp_err"][:, 1].mean()))
np.savez(a.out, **{k: np.asarray(v) for k, v in r.items()})
