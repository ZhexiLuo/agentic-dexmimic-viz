import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def quat(rot):
    return rot.as_quat(scalar_first=True)


def rotation(q):
    return Rotation.from_quat(q, scalar_first=True)


def wrist_frame(q):
    return rotation(q) * Rotation.from_matrix([[0, 0, 1], [0, -1, 0], [1, 0, 0]])


def solve(task):
    model = mj.MjModel.from_xml_path(str(task.scene_xml))
    data = mj.MjData(model)
    p, q = task.demo.part_pose("prism")
    basis = wrist_frame(q[0])
    data.qpos[:7] = np.r_[p[0], q[0]]
    data.qpos[10:14] = quat(basis)
    data.qpos[36:39] = [0.6, -0.2, 1.1]
    shapes = [
        [11, 13, 15],
        [19, 21, 23, 25],
        [29, 31, 33, 35],
        [39, 41, 43, 45],
        [51, 53, 55, 57],
    ]
    home = np.array(
        [
            33,
            -8,
            118,
            1.52,
            -0.20,
            0.68,
            0.02,
            0.55,
            0.17,
            -0.03,
            1.05,
            0.55,
            0.17,
            0,
            1.05,
            0.55,
            0.17,
            0.02,
            0.98,
            0.55,
            0.05,
            0.16,
            0.08,
            0.88,
            0.5,
        ]
    )
    targets = np.array(
        [[23, -10, -13], [0, -32, 31], [0, -10, 31], [0, 12, 31], [0, 38, 30]]
    )

    def cost(v):
        data.qpos[7:10] = p[0] - basis.apply(v[:3]) * 0.001
        data.qpos[14:36] = v[3:]
        mj.mj_forward(model, data)
        distances = [
            [mj.mj_geomDistance(model, data, 3, g, 0.08, None) * 1000 for g in group]
            for group in shapes
        ]
        tips = basis.inv().apply(data.xpos[[10, 16, 22, 28, 35]] - p[0]) * 1000
        return np.concatenate(
            [
                (v[:3] - home[:3]) * 0.45,
                (v[3:] - home[3:]) * 6,
                (tips - targets).ravel() * 0.5,
                [8 * (min(ds) + 0.4) for ds in distances],
                [3 * (min(ds[1:]) + 0.35) for ds in distances],
                [
                    min(
                        0,
                        min(
                            (c.dist for c in data.contact if 3 not in c.geom), default=0
                        ),
                    )
                    * 6000
                ],
            ]
        )

    low, high = model.actuator_ctrlrange[:22].T
    res = least_squares(
        cost,
        home,
        bounds=(np.r_[[20, -23, 95], low], np.r_[[65, 20, 150], high]),
        diff_step=1e-4,
        max_nfev=60,
    )
    return res.x
