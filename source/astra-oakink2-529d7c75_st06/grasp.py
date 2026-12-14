import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R


def points(model):
    names = ["hand_C_MC"]
    for finger in ["thumb", "index", "middle", "ring", "pinky"]:
        links = ("MC", "PP") if finger == "thumb" else ("PP", "MP")
        names.extend(f"{finger}_{part}" for part in (*links, "DP", "fingertip"))
    return [model.body("right_" + name).id for name in names]


def rotation(q):
    return R.from_quat(np.roll(q, -1, axis=-1))


def quat(r):
    return np.roll(r.as_quat(), 1, axis=-1)


def solve(model, hand, opening=0.0, initial=None):
    data = mj.MjData(model)
    ids = points(model)
    wr = R.from_matrix([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
    q0 = np.r_[
        [-0.154, -0.226, 0.835],
        [0, 0, -0.7],
        [1.15, 0, 0.2, 0, 0.45],
        [0.1, 0, 0.7, 0.6] * 3,
        [0.1, 0.35, 0, 0.8, 0.6],
    ]
    lower, upper = model.jnt_range[-22:].T
    targets = np.array(
        [
            [-0.168, -0.102, 0.761],
            [-0.037, -0.055, 0.787],
            [-0.040, -0.078, 0.761],
            [-0.047, -0.109, 0.761],
            [-0.053, -0.139, 0.761],
        ]
    )
    targets[0, 0] += opening
    if initial is not None:
        q0 = initial.copy()

    def update(x):
        data.qpos[-29:] = np.r_[x[:3], quat(R.from_rotvec(x[3:6]) * wr), x[6:]]
        mj.mj_kinematics(model, data)

    def residual(x):
        update(x)
        xyz = data.xpos[ids]
        axis = xyz[4::4] - xyz[3::4]
        sep = np.linalg.norm(xyz[5:17] - xyz[9:21], axis=1)
        return np.r_[
            ((xyz[4::4] - targets) * 1200).ravel(),
            ((xyz - hand) * 32).ravel(),
            (x - q0) * 1.5,
            ((axis - [0, 0, -0.026]) * 105).ravel(),
            np.minimum(0, sep - 0.022) * 1300,
            np.diff(x[12:23:4]) * 7,
            np.diff(x[11:22:4]) * 3,
        ]

    result = least_squares(
        residual,
        q0,
        bounds=(np.r_[np.full(6, -np.inf), lower], np.r_[np.full(6, np.inf), upper]),
        max_nfev=65,
    )
    update(result.x)
    return data.qpos[-29:].copy(), result.x
