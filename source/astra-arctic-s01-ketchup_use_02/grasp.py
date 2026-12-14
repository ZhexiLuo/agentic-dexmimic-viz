import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R


def fit_grasp(m, side, ids, ref, init) -> np.ndarray:
    d = mj.MjData(m)
    d.qpos[:8] = [0, 0, 0, 1, 0, 0, 0, 2.4]
    start = 8 + side * 29
    hand = d.qpos[start : start + 29]
    names = ["hand_C_MC", "thumb_MC", "thumb_PP", "thumb_DP", "thumb_elastomer"]
    for finger in ["index", "middle", "ring", "pinky"]:
        names.extend(finger + "_" + link for link in ["PP", "MP", "DP", "elastomer"])
    geoms = [m.geom(("left_", "right_")[side] + name).id for name in names]
    goal = np.array([1, 3, 0, 0, 0] + [1, 0, 1, 0] * 4)
    weight = np.array([10, 0, 2, 2, 5] + [2, 2, 1, 3] * 4)
    base = R.from_quat(init[3:7], scalar_first=True)
    lo, hi = m.actuator_ctrlrange[22 * side : 22 * (side + 1)].T
    center = init[:3] * 1000

    def residual(x):
        hand[:3] = x[:3] * 0.001
        hand[3:7] = (R.from_rotvec(x[3:6]) * base).as_quat(scalar_first=True)
        hand[7:] = x[6:]
        mj.mj_kinematics(m, d)
        mj.mj_fwdPosition(m, d)
        dist = np.array([mj.mj_geomDistance(m, d, 6, g, 0.12, None) for g in geoms]) * 1000
        error = (d.xpos[ids] - ref) * 1000
        contact = (dist - goal) * weight
        collision = np.minimum(dist, 0) * 12
        extra = error[[4, 20]].ravel() * 1.2 if side == 0 else np.zeros(0)
        return np.r_[
            extra,
            error.ravel() * 0.24,
            error[4::4].ravel() * 0.6,
            contact,
            collision,
            (x[6:] - init[7:]) * 18,
            x[3:6] * (36 if side else 47),
            (x[:3] - center) * (0.5 if side else 0.65),
        ]

    x0 = np.r_[init[:3] * 1000, np.zeros(3), init[7:]]
    result = least_squares(
        residual, x0, bounds=(np.r_[[-np.inf] * 6, lo], np.r_[[np.inf] * 6, hi]), max_nfev=48, ftol=1e-5
    )
    residual(result.x)
    return hand.copy()


def squeeze(g, a):
    cmd = g.copy()
    cmd[7:] += a * np.array(
        [0.06, 0.22, 0.22, 0, 0.25] + [0.17, 0, 0.33, 0.15] * 3 + [0, 0.1, 0, 0.2, 0.1]
    )
    return cmd
