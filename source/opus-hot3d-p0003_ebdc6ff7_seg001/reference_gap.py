"""Diagnostic (not used by the controller): distance between the human MANO hand meshes and the reference object.

Shows that during frames 0-45 the object is lifted ~35 cm while the nearest human hand surface stays ~10 cm (right)
and >13 cm (left) away from the object surface, i.e. the reference hand-object registration is inconsistent.

    python reference_gap.py --task <task dir> [--step 6]
"""

import argparse

import mujoco
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--step", type=int, default=6)
    args = ap.parse_args()
    import h2r_io
    task = h2r_io.load_task(args.task)
    demo = task.demo
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    part = demo.part_order[0]
    geom = model.geom(f"{part}_visual")
    mid = geom.dataid[0]
    V = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
    F = model.mesh_face[model.mesh_faceadr[mid]:model.mesh_faceadr[mid] + model.mesh_facenum[mid]]
    tri = V[F]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(F), 200000, p=area / area.sum())
    u, v = rng.random((2, 200000))
    r = np.sqrt(u)
    S = (1 - r)[:, None] * tri[idx, 0] + (r * (1 - v))[:, None] * tri[idx, 1] + (r * v)[:, None] * tri[idx, 2]
    tree = cKDTree(S)
    pos, quat = demo.part_pose(part)
    rot = R.from_quat(quat, scalar_first=True)
    print("frame  t[s]  obj_z[m]  gap_left[m]  gap_right[m]")
    for i in range(0, len(pos), args.step):
        gaps = []
        for side in ("left", "right"):
            local = rot[i].inv().apply(demo.hands[side].vertices_m[i] - pos[i])
            gaps.append(tree.query(local)[0].min())
        print(f"{i:5d} {demo.time_s[i]:5.2f} {pos[i, 2]:8.3f} {gaps[0]:11.3f} {gaps[1]:12.3f}")


if __name__ == "__main__":
    main()
