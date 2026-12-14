import argparse
from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

KEY = [3, 5, 7, 8, 10, 12, 13, 14, 16, 18, 19, 20, 22, 24, 25, 26, 28, 31, 32, 33, 35]
MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
PALM = Rot.from_matrix([[0, 1, 0], [0, 0, 1], [1, 0, 0]])


def quat(r):
    return r.as_quat(scalar_first=True)


def rot(q):
    return Rot.from_quat(q, scalar_first=True)


def load(path):
    task = h2r_io.load_task(path)
    demo = task.demo
    p, q = demo.part_pose("ring")
    ref = demo.hands["left"].joints_m[:, MANO]
    return mj.MjModel.from_xml_path(str(Path(path) / "scene.xml")), p, rot(q), ref


def basis(r):
    y = -r.as_matrix()[:, 1]
    x = np.cross(y, [0, 0, 1])
    x /= np.linalg.norm(x)
    return Rot.from_matrix(np.column_stack([x, y, np.cross(x, y)]))


def vertices(m, g):
    k = m.geom_dataid[g]
    start = m.mesh_vertadr[k]
    return m.mesh_vert[start : start + m.mesh_vertnum[k]].astype(float)


def fit(m: mj.MjModel, p: np.ndarray, r: Rot, ref: np.ndarray) -> np.ndarray:
    a = mj.MjData(m)
    a.qpos[:3] = [0, 0, 1.2]
    a.qpos[3:7] = quat(Rot.from_euler("x", np.pi))
    a.qpos[36:39] = [1, 1, 1]
    frame = basis(r[0])
    goal = ((ref - p[:, None]) @ frame.as_matrix()).mean(axis=0)
    goal = 0.5 * goal + 0.5 * (ref[0] - p[0]) @ frame.as_matrix()
    goal[[4, 8, 12, 16, 20]] = (
        np.array(
            [[-7, 4, 60], [-46, 24, -37], [-15, 29, -58], [11, 29, -58], [46, 12, -38]]
        )
        * 0.001
    )
    # Only left-hand collision meshes enter the cylindrical clearance cost.
    geoms = [g for g in range(27, 81) if m.geom_contype[g]]
    vs = [vertices(m, g) for g in geoms]
    ids = np.repeat(geoms, list(map(len, vs)))
    vs = np.concatenate(vs)
    weights = np.ones((21, 1))
    weights[4::4] = 2.5
    targets = [38, 44, 54, 64, 80]

    def cost(u: np.ndarray) -> np.ndarray:
        a.qpos[7:10] = u[:3] * 0.1 + a.qpos[:3]
        a.qpos[10:14] = quat(Rot.from_rotvec(u[3:6]) * PALM)
        a.qpos[14:36] = u[6:]
        mj.mj_forward(m, a)
        v = (
            np.einsum("ijk,ik->ij", a.geom_xmat[ids].reshape(-1, 3, 3), vs)
            + a.geom_xpos[ids]
            - a.qpos[:3]
        )
        sdf = np.maximum(np.hypot(v[:, 0], v[:, 2]) - 0.05, abs(v[:, 1]) - 0.02)
        dist = np.full(81, 1.0)
        np.minimum.at(dist, ids, sdf)
        selfdist = np.zeros((81, 81))
        for c in a.contact:
            i, j = sorted(c.geom)
            if i >= 27:
                selfdist[i, j] = min(selfdist[i, j], c.dist)
        dx = a.xpos[KEY] - a.qpos[:3] - goal
        return np.r_[
            (dx * weights).ravel(),
            0.018 * (u[3:] - initial[3:]),
            12 * np.minimum(dist[geoms] - 0.0005, 0),
            20 * (dist[targets] + 0.0006),
            15 * selfdist[np.triu_indices(81, 1)],
        ]

    initial = np.array(
        [0, -1.5, -0.045, -0.36, 0.0, 0.0, 1.45, 0.0, 0.3, 0.0, 0.3]
        + [0.45, 0.0, 0.4, 0.4] * 3
        + [0.1]
        + [0.45, 0.0, 0.4, 0.4]
    )
    bounds = np.vstack([np.tile([-3, 3], (6, 1)), m.jnt_range[2:24]]).T
    # Leave some joint travel for the walking motion.
    bounds[:, 6:] += np.array([0.055, -0.055])[:, None]
    sol = least_squares(cost, initial, bounds=bounds, max_nfev=50)
    cost(sol.x)
    a.qpos[7:10] -= a.qpos[:3]
    return a.qpos[7:36].copy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    np.save(args.output, fit(*load(args.task)))
