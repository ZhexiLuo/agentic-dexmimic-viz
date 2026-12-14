"""Apply saved CEM offsets (N, 28) to a retargeted plan and write a deployable plan.npz."""
import sys
import numpy as np
from scipy.spatial.transform import Rotation as R
plan, offsets, out = sys.argv[1:4]
z = dict(np.load(plan, allow_pickle=True)); o = np.load(offsets)
z["wrist_pos"] = z["wrist_pos"] + o[:, :3]
z["wrist_quat"] = (R.from_quat(z["wrist_quat"], scalar_first=True) * R.from_rotvec(o[:, 3:6])).as_quat(scalar_first=True)
z["fingers"] = z["fingers"] + o[:, 6:]
np.savez(out, **z)
