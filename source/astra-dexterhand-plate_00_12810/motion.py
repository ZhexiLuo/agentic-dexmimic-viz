import mujoco as mj
import numpy as np
from grasp import reference, settle
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import RotationSpline


def bound(x: np.ndarray, cap: float) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True) / cap, 1.0)


def retarget(p: np.ndarray, r: R, hand: np.ndarray, local: np.ndarray) -> tuple[np.ndarray, R]:
    reference = np.einsum("tji,tkj->tki", r.as_matrix(), hand - p[:, None])
    rot = R.identity(len(p))
    trans = np.zeros_like(p)
    weight = np.ones(21)
    weight[4::4] = 3
    # Reweight distances and project pose changes onto translation and rotation balls.
    for _ in range(12):
        x = np.einsum("tij,kj->tki", rot.as_matrix(), local)
        residual = reference - x - trans[:, None]
        w = weight / np.sqrt(np.sum(residual**2, 2) + 0.00015)
        w = (w / w.sum(1, keepdims=True))[:, :, None]
        shift = (w * residual).sum(1)
        trans = bound(trans + shift, 0.034)
        y = x - (w * x).sum(1, keepdims=True)
        gradient = (np.cross(y, residual) * w).sum(1)
        rot = R.from_rotvec(bound((R.from_rotvec(gradient * 360) * rot).as_rotvec(), 0.295))
    # Leave extra servo tracking margin during fast flips and at the stationary start.
    speed = np.r_[0, (r[1:] * r[:-1].inv()).magnitude() * 30]
    fast = np.clip((gaussian_filter1d(speed, 4) - 1.7) / 2.1, 0, 1)[:, None]
    ramp = np.clip(np.arange(len(p)) / 10, 0, 1)[:, None]
    return p + r.apply(trans * ramp * (1 - 0.68 * fast)), r * R.from_rotvec(
        rot.as_rotvec() * ramp * (1 - 0.4 * fast)
    )


def plan(task) -> tuple[np.ndarray, np.ndarray, np.ndarray, R, np.ndarray, R, R]:
    p, r, h = reference(task)
    model = mj.MjModel.from_xml_path(str(task.scene_xml))
    rel, offset, points, joints, command = settle(model)
    yaw = R.from_euler("y", -0.21)
    grasp_rotation = rel * yaw.inv()
    start = r[0] * grasp_rotation.inv()
    initial = np.r_[p[0] - start.apply(offset), start.as_quat(scalar_first=True), joints]
    center, pose = retarget(p, r, h, yaw.apply(points))
    wrist = pose * grasp_rotation.inv()
    time = task.demo.time_s
    t = np.arange(round(time[-1] * 300) + 1) / 300
    rs = R.from_matrix(gaussian_filter1d(wrist.as_matrix(), 2.35, axis=0))
    orientation = RotationSpline(time, rs)
    pos = CubicSpline(time, gaussian_filter1d(center, 2.35, axis=0) - rs.apply(offset))
    rot = orientation(t)
    # Invert the nominal wrist springs using damping/gain and effective inertia/gain.
    translation = pos(t) + 0.208 * pos(t, 1) + 0.0106 * pos(t, 2) + [0, 0, 0.00165]
    action = rot * R.from_rotvec(0.20357 * orientation(t, 1) + 0.0102 * orientation(t, 2))
    return initial, command, translation, action, offset, grasp_rotation, rot
