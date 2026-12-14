import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
SIDES = ("left", "right")


def rotation(q: np.ndarray) -> Rotation:
    return Rotation.from_quat(q[..., [1, 2, 3, 0]])


def quat(rot: Rotation) -> np.ndarray:
    return rot.as_quat()[..., [3, 0, 1, 2]]


def keypoints(model: mj.MjModel, side: str) -> list[int]:
    names = ["hand_C_MC"]
    for digit in ("thumb", "index", "middle", "ring", "pinky"):
        links = ("MC", "PP") if digit == "thumb" else ("PP", "MP")
        names.extend(f"{digit}_{link}" for link in (*links, "DP", "fingertip"))
    return [model.body(f"{side}_{name}").id for name in names]


def smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    return gaussian_filter1d(x, sigma, axis=0, mode="nearest")


def fit_hand(model: mj.MjModel, hand: int, goals: np.ndarray) -> np.ndarray:
    data = mj.MjData(model)
    ids = keypoints(model, SIDES[hand])
    start = 8 + 29 * hand
    q = data.qpos[start:start + 29]
    dv = np.zeros(model.nv)
    cols = slice(7 + hand * 28, 35 + hand * 28)
    lower, upper = model.actuator_ctrlrange[22 * hand:22 * hand + 22].T
    weights = np.repeat([1.4] + [0.7, 0.8, 1.0, 2.4] * 5, 3)
    jac = np.empty((21, 3, model.nv))
    mj.mj_kinematics(model, data)
    points = data.xpos[ids] - q[:3]
    q[:3] = goals[0, 0]
    rot, _ = Rotation.align_vectors(goals[0] - q[:3], points)
    q[3:7] = quat(rot)
    path = []
    for frame, goal in enumerate(goals):
        prev = q.copy()
        for _ in range(30 if frame == 0 else 6):
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            for j, body in enumerate(ids):
                mj.mj_jacBody(model, data, jac[j], None, body)
            mat = jac.reshape(63, -1)[:, cols] * weights[:, None]
            err = (goal - data.xpos[ids]).ravel() * weights
            lhs = mat.T @ mat + np.diag([.02] * 3 + [.002] * 3 + [.00035] * 22)
            rhs = mat.T @ err
            rhs[6:] += .00024 * (prev[7:] - q[7:]) - .00001 * q[7:]
            step = np.linalg.solve(lhs, rhs)
            fixed = np.flatnonzero((q[7:] + step[6:] < lower) | (q[7:] + step[6:] > upper)) + 6
            step[6:] = np.clip(q[7:] + step[6:], lower, upper) - q[7:]
            rhs -= lhs[:, fixed] @ step[fixed]
            lhs[fixed, :] = 0
            lhs[:, fixed] = 0
            lhs[fixed, fixed] = 1
            rhs[fixed] = step[fixed]
            dv[cols] = np.linalg.solve(lhs, rhs)
            mj.mj_integratePos(model, data.qpos, dv, .85)
            q[7:] = np.clip(q[7:], lower, upper)
        path.append(q.copy())
    return np.array(path)


def build(task) -> np.ndarray:
    model = mj.MjModel.from_xml_path(str(task.scene_xml))
    goals = [task.demo.hands[side].joints_m[:, MANO] for side in SIDES]
    path = np.stack([fit_hand(model, i, goal) for i, goal in enumerate(goals)], axis=1)
    path[:, :, :3] = smooth(path[:, :, :3], 1.15)
    path[:, :, 3:7] = smooth(path[:, :, 3:7], 1.65)
    path[:, :, 3:7] /= np.linalg.norm(path[:, :, 3:7], axis=-1, keepdims=True)
    path[:, :, 7:] = smooth(path[:, :, 7:], 1.15)
    return path
