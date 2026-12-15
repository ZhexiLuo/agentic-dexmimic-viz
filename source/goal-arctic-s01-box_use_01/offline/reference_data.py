import os, sys, json
from pathlib import Path
import numpy as np
import mujoco as mj
import h2r_io
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plan import reference, points, solve, smooth, commands

t = h2r_io.load_task(os.environ["TASK"])
d = t.demo
m = mj.MjModel.from_xml_path(str(t.scene_xml))
a = mj.MjData(m)
h = reference(t)
ids = points(m)
x, u = d.part_pose("bottom")
r = R.from_quat(u, scalar_first=True)
b = x + r.apply(np.tile(m.body_ipos[1], (len(x), 1)))


def measure(q):
    n = len(q)
    rr = R.from_quat(q[:, 3:7], scalar_first=True)
    actual = q[:, :3] + rr.apply(np.tile(m.body_ipos[1], (n, 1)))
    e = []
    for i, z in enumerate(q):
        a.qpos[:] = z
        mj.mj_kinematics(m, a)
        e.append(np.linalg.norm(a.xpos[ids] - h[i], axis=-1) * 1000)
    e = np.array(e)
    return np.c_[
        (actual - b[:n]) * 1000,
        (r[:n].inv() * rr).magnitude() * 57.3,
        np.rad2deg(q[:, 7] - d.arrays["joint_hinge_rad"].ravel()[:n]),
        e.mean(2),
        e[:, :, 4::4].mean(2),
    ]


raw = smooth(solve(t, m, h), 1.1)
act = commands(m, raw)
rot = r * r[0].inv() * R.from_euler("z", 0.015)
