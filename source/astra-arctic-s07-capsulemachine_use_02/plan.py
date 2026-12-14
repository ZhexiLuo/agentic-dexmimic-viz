from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
FINGERS = ["thumb", "index", "middle", "ring", "pinky"]


def points(model, side: str) -> list[int]:
    ids = [model.body(f"{side}_hand_C_MC").id]
    for digit in FINGERS:
        bones = ["MC", "PP", "DP"] if digit == "thumb" else ["PP", "MP", "DP"]
        ids.extend(
            model.body(f"{side}_{digit}_{link}").id for link in bones + ["fingertip"]
        )
    return ids


def rotation(quat: np.ndarray) -> Rotation:
    return Rotation.from_quat(quat[..., [1, 2, 3, 0]])


def wxyz(rot: Rotation) -> np.ndarray:
    return rot.as_quat()[..., [3, 0, 1, 2]]


def smooth(x: np.ndarray, width: float) -> np.ndarray:
    return gaussian_filter1d(x, width, axis=0, mode="nearest")


def fit_hand(model, side: str, target: np.ndarray) -> np.ndarray:
    data = mj.MjData(model)
    joint = model.joint(f"{side}_wrist_joint")
    p, v = int(joint.qposadr[0]), int(joint.dofadr[0])
    ids = points(model, side)
    q = data.qpos[p : p + 29]
    limits = model.jnt_range[joint.id + 1 : joint.id + 23].T
    mj.mj_kinematics(model, data)
    palm = [5, 9, 13, 17]
    start = target[0, palm] - target[0, 0]
    rest = data.xpos[np.array(ids)[palm]] - q[:3]
    q[:3] = target[0, 0]
    q[3:7] = wxyz(Rotation.align_vectors(start, rest)[0])
    q[7:] = (
        [0.85, 0, 0.25, 0, 0.2] + [0.3, 0, 0.45, 0.25] * 3 + [0.08, 0.35, 0, 0.55, 0.35]
    )
    jac = np.empty((21, 3, model.nv))
    weight = np.ones((21, 1))
    weight[4::4] = 2.6
    delta = np.zeros(model.nv)
    result = []
    reg = np.diag(np.r_[[0.24] * 3, [0.032] * 3, [0.023] * 22] ** 2)
    for i, goal in enumerate(target):
        for _ in range(22 if i == 0 else 4):
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            for j, b in enumerate(ids):
                mj.mj_jacBody(model, data, jac[j], None, b)
            a = (jac[:, :, v : v + 28] * weight[:, :, None]).reshape(-1, 28)
            b = ((goal - data.xpos[ids]) * weight).ravel()
            h, g = a.T @ a + reg, a.T @ b
            step = np.linalg.solve(h, g)
            locked = (
                np.where(
                    ((q[7:] <= limits[0]) & (step[6:] < 0))
                    | ((q[7:] >= limits[1]) & (step[6:] > 0))
                )[0]
                + 6
            )
            h[locked, locked] += 10
            delta[v : v + 28] = np.linalg.solve(h, g).clip(-0.32, 0.32)
            mj.mj_integratePos(model, data.qpos, delta, 1.0)
            q[7:] = q[7:].clip(*limits)
        result.append(q.copy())
    return np.array(result)


def load_share(n: int) -> np.ndarray:
    indices = [
        0,
        86,
        96,
        106,
        117,
        131,
        144,
        212,
        226,
        307,
        325,
        400,
        414,
        490,
        507,
        585,
        597,
        680,
        694,
        702,
    ]
    left = np.array([0, 0, 0.6, 0.5, 0.3, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0])
    total = np.array([0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0])
    return np.array([np.interp(np.arange(n), indices, x) for x in [left, total - left]])


def servo_targets(q: np.ndarray, load: np.ndarray, limits: np.ndarray) -> np.ndarray:
    q = smooth(q, 1.35)
    r = rotation(q[:, 3:7])
    v = np.gradient(q, axis=0) * 30
    a = np.gradient(v, axis=0) * 30
    w = (r[:-2].inv() * r[2:]).as_rotvec() * 15
    w = np.pad(w, ((1, 1), (0, 0)))
    alpha = np.gradient(w, axis=0) * 30
    cmd = q.copy()
    cmd[:, :3] += 0.208 * v[:, :3] + 0.0108 * a[:, :3]
    cmd[:, 2] += 0.035 * load
    dr = 0.203 * w + 0.0102 * alpha
    dr *= np.minimum(1, 2.85 / (np.linalg.norm(dr, axis=1, keepdims=True) + 1e-9))
    cmd[:, 3:7] = wxyz(r * Rotation.from_rotvec(dr))
    curl = np.array(
        [0.12, 0, 0.16, 0, 0.09]
        + [0.16, 0, 0.11, 0.06] * 3
        + [0.05, 0.14, 0, 0.1, 0.05]
    )
    cmd[:, 7:] = (q[:, 7:] + 0.046 * v[:, 7:] + load[:, None] * curl).clip(*limits)
    return cmd


synergy = np.array(
    [
        [1, 0, 0.6, 0.15] * 3 + [0, 1, 0, 0.6, 0.15],
        [1, 0, 0.5, 0.3, 0.6, 0, 0.4, 0.2] + [0] * 9,
        [0] * 8 + [0.75, 0, 0.4, 0.2, 0, 1, 0, 0.5, 0.2],
    ]
)


def offset(
    poses: np.ndarray, frames: np.ndarray, params: np.ndarray, r: Rotation
) -> np.ndarray:
    xx = poses.copy()
    start, end = frames[0], frames[-1] + 1
    f = slice(start, end)
    off = CubicSpline(frames, params, bc_type="clamped")(np.arange(start, end))
    xx[f, :, :3] += np.einsum("nij,nkj->nki", r[f].as_matrix(), off[:, :, :3]) * 0.001
    xx[f, :, 7:12] += off[:, :, 3:8] * 0.01
    if off.shape[-1] == 11:
        xx[f, :, 12:] += (off[:, :, 8:] * 0.01) @ synergy
    return xx


def inverse_kinematics(task, model) -> np.ndarray:
    return np.stack(
        [
            fit_hand(model, s, task.demo.hands[s].joints_m[:, MANO])
            for s in task.hand_sides
        ],
        axis=1,
    )


def controls(poses: np.ndarray, model) -> np.ndarray:
    limits = model.actuator_ctrlrange.reshape(2, 22, 2).transpose(2, 0, 1)
    loads = load_share(len(poses))
    return np.stack(
        [servo_targets(poses[:, k], loads[k], limits[:, k]) for k in range(2)], axis=1
    )


def build(task_path: Path) -> tuple[np.ndarray, np.ndarray]:
    task = h2r_io.load_task(task_path)
    model = mj.MjModel.from_xml_path(str(task.scene_xml))
    poses = inverse_kinematics(task, model)
    r = rotation(task.demo.part_pose("bottom")[1])
    for file in sorted(Path(__file__).with_name("knots").glob("*.npz")):
        with np.load(file) as part:
            poses = offset(poses, part["frames"], part["param"], r)
    return poses[0], controls(poses, model)
