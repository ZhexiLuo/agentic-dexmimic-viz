import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from grasp import Pinch, Rot, quat, rot, references, TIPS


def filtered(x: np.ndarray, sigma: float = 2) -> np.ndarray:
    return gaussian_filter1d(x, sigma, axis=0, mode="nearest")


def angles(w: np.ndarray, h: int) -> Rot:
    """Initialize each wrist from the shaft tilt and a smoothed yaw schedule."""
    t = np.arange(len(w))
    axis = rot(w[0]).apply([0, 0, 1])
    align = Rot.from_rotvec(np.cross([0, 0, 1], axis))
    yaw = np.interp(
        t,
        [0, 12, 28, 40, 55, 75, 90, 110, 140, 154, 173, 195, 213, 230],
        [0, 3, 5, 0, -32, -58, -59, -60, -60, -62, -74, -70, -76, -76]
        if h
        else [0, -9, -17, -16, -15, -13, -17, -16, -17, -22, -31, -35, -51, -78],
    )
    return Rot.from_euler("z", filtered(yaw, 3)[:, None], degrees=True) * align


def refine(ref, points, p, rotation_err) -> np.ndarray:
    """Balance both hand fits and shaft pose errors in millimeters and scaled radians."""
    n = len(p)
    time = np.arange(n)
    sep = np.interp(time, [0, 20, 45, 80, 135, 157, 169, 195], [40, 34, 34, 35, 35, 30, 24, 24])
    hand_floor = np.interp(time, [0, 145, 175, 195, 230], [0.07, 0.07, 0.12, 0.25, 0.28])

    def objective(x):
        x = x.reshape(n, 2, 6)
        center = x[:, :, :3]
        angle = x[:, :, 3:]
        mat = Rot.from_rotvec(angle.reshape(-1, 3) / 60).as_matrix().reshape(n, 2, 3, 3)
        y = points @ mat.swapaxes(-1, -2)
        diff = center[:, :, None] + y - ref
        dist = np.sqrt(np.sum(diff**2, 3) + 4.0)
        key = dist.mean(2) / 35
        tip = dist[:, :, TIPS].mean(2) / 25
        pos = (center - p) / 44
        ang = (angle - rotation_err) / 25
        psq = np.sum(pos**2, axis=2)
        asq = np.sum(ang**2, axis=2)

        def penalty(z):
            return np.maximum(z - 0.6, 0) ** 2 + 0.05 * z

        def slope(z):
            return 2 * np.maximum(z - 0.6, 0) + 0.05

        loss = penalty(key**2) + penalty(tip**2) + penalty(psq) + penalty(asq)
        gkey = (slope(key**2) + hand_floor[:, None]) * 2 * key / (35 * 21)
        gtip = (slope(tip**2) + hand_floor[:, None]) * 2 * tip / (25 * 5)
        weights = np.broadcast_to(gkey[:, :, None], dist.shape).copy()
        weights[:, :, TIPS] += gtip[:, :, None]
        grad = diff * (weights / dist)[:, :, :, None]
        dc = grad.sum(2) + 2 * pos * slope(psq)[:, :, None] / 44
        # Pull spatial moments back through the rotation vector Jacobian.
        phi = angle / 60
        norm = np.linalg.norm(phi, axis=2, keepdims=True)
        moment = np.cross(y, grad).sum(2)
        cross = np.cross(phi, moment)
        first = 0.5 * np.sinc(norm / (2 * np.pi)) ** 2
        second = np.where(norm < 1e-4, 1 / 6, (1 - np.sinc(norm / np.pi)) / np.maximum(norm**2, 1e-12))
        da = (moment - first * cross + second * np.cross(phi, cross)) / 60 + 2 * ang * slope(asq)[
            :, :, None
        ] / 25
        loss += hand_floor[:, None] * (key**2 + tip**2)
        gap = np.maximum(sep + center[:, 0, 0] - center[:, 1, 0], 0)
        dc[:, :, 0] += gap[:, None] * [0.3, -0.3]
        loss += 0.075 * gap[:, None] ** 2
        da += 0.001 * angle
        loss += 0.0005 * (angle**2).sum(2)
        return loss.sum(), np.concatenate((dc, da), axis=2).ravel()

    init = np.concatenate((p, np.zeros_like(p)), axis=2)
    result = minimize(objective, init.ravel(), method="L-BFGS-B", jac=True, options={"maxiter": 130})
    x = filtered(result.x.reshape(n, 2, 6), 2)
    x[:, :, :3] += np.clip(1 - time[:, None, None] / 14, 0, 1) * (p[0] - x[0, :, :3])
    x[:, :, 3:] *= np.clip(time[:, None, None] / 14, 0, 1)
    return x


def wrist_action(wrist, orient, u) -> np.ndarray:
    """Compensate pose-servo damping and translational inertia at 30 Hz."""
    wrist = filtered(wrist, 2)
    target = (
        wrist + 6.5 * np.gradient(wrist, axis=0) + 9.8 * np.gradient(np.gradient(wrist, axis=0), axis=0)
    )
    omega = (orient[1:] * orient[:-1].inv()).as_rotvec()
    command = Rot.from_rotvec(6.3 * np.vstack([omega, omega[-1]])) * orient
    return np.c_[target, quat(command), np.broadcast_to(u, (len(wrist), 22))]


def generate(task) -> tuple[np.ndarray, np.ndarray]:
    demo = task.demo
    ref = references(task)
    objects = [demo.part_pose(part) for part in demo.part_order]
    p = np.stack([o[0] for o in objects], axis=1)
    pin = Pinch(task)
    q, u, y = pin.solve((ref[0, 0] - p[0, 0]) * 1000)
    initial, commands, points, rotation_err, grasps = [], [], [], [], []
    for h, (_, w) in enumerate(objects):
        s = 1 - 2 * h
        mirror = np.diag([s, 1, 1])
        root = Rot.from_matrix(mirror @ rot(q[3:7]).as_matrix() @ np.diag([1, s, 1]))
        turn = angles(w, h) * Rot.from_euler("z", 23.5 * h, degrees=True)
        offset = turn.apply(mirror @ q[:3])
        orient = turn * root
        initial.append(np.r_[p[0, h] + offset[0], quat(orient[0]), q[7:]])
        points.append(y @ mirror @ turn.as_matrix().transpose(0, 2, 1))
        delta = rot(w) * rot(w[0]).inv() * turn[0] * turn.inv()
        rotation_err.append(delta.as_rotvec() * 60)
        grasps.append((offset, orient, u))
    points = np.stack(points, axis=1)
    result = refine(ref * 1000, points * 1000, p * 1000, np.stack(rotation_err, axis=1))
    for h, (offset, orient, u) in enumerate(grasps):
        correction = Rot.from_rotvec(result[:, h, 3:] / 60)
        wrist = result[:, h, :3] * 0.001 + correction.apply(offset)
        commands.append(wrist_action(wrist, correction * orient, u))
    return np.hstack(initial), np.column_stack(commands)
