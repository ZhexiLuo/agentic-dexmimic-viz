import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d

from grasp import BODIES, MANO, rotation


def clip_norm(x: np.ndarray, size: float) -> np.ndarray:
    return x / np.maximum(1.0, np.linalg.norm(x, axis=-1, keepdims=True) / size)


def fit(task, pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit the grasp to MANO points within a limited cylinder pose adjustment."""
    rotlim, distlim = 0.375, 0.034
    model = mj.MjModel.from_xml_path(str(task.scene_xml))
    data = mj.MjData(model)
    data.qpos[7:36] = pose
    mj.mj_kinematics(model, data)
    human = task.demo.hands["left"].joints_m[:, MANO]
    p, q = task.demo.part_pose("cylinder")
    r = rotation(q)
    ref = (r * r[0].inv()).as_matrix() @ (data.xpos[BODIES] - p[0]).T
    ref = ref.transpose(0, 2, 1)
    goal = human - p[:, None]
    turn = np.zeros_like(p)
    shift = np.zeros_like(p)
    for _ in range(28):
        x = ref @ Rotation.from_rotvec(turn).as_matrix().transpose(0, 2, 1)
        delta = goal - x - shift[:, None]
        d = np.sqrt(0.00015 + np.sum(delta**2, axis=2))
        hand = d.mean(1)
        tips = d[:, 4::4].mean(1)
        # Give extra weight to fingertips when they have less error margin.
        w = np.ones_like(d)
        w[:, 4::4] += 6 * np.exp(np.clip((tips - hand + 0.010) * 145, -4, 4))[:, None]
        w /= d
        w /= w.sum(1, keepdims=True)
        step = np.sum(delta * w[:, :, None], 1)
        new_shift = clip_norm(shift + 0.55 * step, distlim)
        gradient = np.sum(np.cross(x, delta - (new_shift - shift)[:, None]) * w[:, :, None], 1)
        turn = clip_norm(turn + 100 * gradient, rotlim)
        shift = new_shift
    fade = np.clip(np.arange(len(p)) / 7.0, 0.0, 1.0)[:, None]
    turn = gaussian_filter1d(turn, 1.4, axis=0) * fade
    shift = gaussian_filter1d(shift, 1.1, axis=0) * fade
    curvature = np.linalg.norm(np.gradient(np.gradient(p, axis=0), axis=0), axis=1)
    orientation = Rotation.from_rotvec(turn) * r
    speed = np.r_[0.0, (orientation[1:] * orientation[:-1].inv()).magnitude()] / 2
    motion = gaussian_filter1d(np.clip((speed - 0.033) / 0.055 + curvature * 85, 0.0, 1.0), 2)
    shift *= 1 - 0.62 * motion[:, None]
    return p + shift, orientation.as_quat(scalar_first=True)
