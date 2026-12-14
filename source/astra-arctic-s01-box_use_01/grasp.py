import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial.transform import Rotation as R


def rot(q):
    return R.from_quat(np.roll(q, -1, axis=-1))


def quat(r):
    return np.roll(r.as_quat(), 1, axis=-1)


def window(t, a, b, c, d):
    u = np.clip(np.minimum((t - a) / (b - a), (d - t) / (d - c)), 0, 1)
    return u * u * (3 - 2 * u)


def lock(q, x, A, side, k, times, shift, delta, twist=(0, 0, 0)):
    s = q[:, side]
    w = window(np.arange(len(q)), *times)
    pos = A[k].T @ (s[k, :3] - x[k]) + np.array(shift) * 0.001
    r = Rotation.from_matrix(
        A @ Rotation.from_rotvec(twist).as_matrix() @ A[k].T
    ) * rot(s[k, 3:7])
    fingers = s[k, 7:] + delta
    s[:, :3] += w[:, None] * (x + A @ pos - s[:, :3])
    r0 = rot(s[:, 3:7])
    s[:, 3:7] = quat(Rotation.from_rotvec(w[:, None] * (r * r0.inv()).as_rotvec()) * r0)
    s[:, 7:] += w[:, None] * (fingers - s[:, 7:])
    return w


def grasp(q, x, A, p):
    kl, kr, y, z, fx, fz, curl, thumb, dx, dy, dz, rx = p
    q = q.copy()
    wrench = np.zeros((len(q), 2, 6))
    for side, k in enumerate((kl, kr)):
        sign = 1 - 2 * side
        d = np.zeros(22)
        d[[5, 9, 13, 18]] = curl
        d[[7, 11, 15, 20]] = curl * 0.6
        d[2] = thumb
        lock(
            q,
            x,
            A,
            side,
            int(k),
            (46, 56, 103, 119),
            [sign * dx, y + sign * dy, z + sign * dz],
            d,
            [rx, 0, 0],
        )
        u = window(np.arange(len(q)), 49, 58, 106, 117)[:, None]
        force = u * (A @ [-fx * sign, 0, 0] + np.array([0, 0, fz]))
        wrench[:, side, :3] = force
        v = (
            x
            + A @ np.array([0.093 if side == 0 else -0.247, 0.15, -0.04])
            - q[:, side, :3]
        )
        wrench[:, side, 3:] = rot(q[:, side, 3:7]).inv().apply(np.cross(v, force))
    return q, wrench


def preload(q, wrench, x, A, side, weight, force, contact):
    applied = weight[:, None] * force
    wrench[:, side, :3] += applied
    arm = x + A @ contact - q[:, side, :3]
    wrench[:, side, 3:] += rot(q[:, side, 3:7]).inv().apply(np.cross(arm, applied))


def lid(q, w, x, A, hinge, p, interval=(108, 125, 197, 217)):
    kl, kr, y, z, u, v, h, fx, fz, fz2, curl, thumb, rx, peak, dx = p
    a, b, c, d = interval
    t = np.arange(len(q))
    B = A @ Rotation.from_rotvec(hinge[:, None] * [1, 0, 0]).as_matrix()
    lock(q, x, A, 0, int(kl), interval, [dx, y, z], np.zeros(22), [rx, 0, 0])
    delta = np.zeros(22)
    delta[[5, 9, 13, 18]] = curl
    delta[2] = thumb
    lock(q, x, B, 1, int(kr), (b - 4, b + 10, b + 29, b + 43), [u, v, h], delta)
    weight = window(t, a, b, c, d)
    press = weight * (fx + peak * window(t, b + 18, b + 39, c - 2, d - 3))
    preload(
        q,
        w,
        x,
        A,
        0,
        weight,
        -A[:, :, 0] * press[:, None] + [0, 0, fz],
        [0.092, 0.16, -0.04],
    )
    preload(
        q,
        w,
        x,
        B,
        1,
        weight,
        A[:, :, 0] * press[:, None] + [0, 0, fz2],
        [-0.247, 0.199, 0.012],
    )
    return q, w


def schedule(q, demo):
    x, r = demo.part_pose("bottom")
    A = (rot(r) * rot(r[0]).inv()).as_matrix()
    hinge = demo.arrays["joint_hinge_rad"]
    q, w = grasp(
        q, x, A, [65, 80, -2.4, 0.2, 24, 6.6, -0.134, -0.258, 6.5, 4.9, -7.1, 0.017]
    )
    lid(
        q,
        w,
        x,
        A,
        hinge,
        [
            130,
            153,
            0.24,
            -8.36,
            -3.64,
            17.3,
            -5.5,
            4.37,
            4.52,
            4.98,
            0.094,
            0.068,
            -0.075,
            6.21,
            11.5,
        ],
    )
    t = np.arange(len(q))
    for side, k in enumerate((501, 513)):
        sign = 1 - 2 * side
        lock(
            q,
            x,
            A,
            side,
            k,
            (478, 490, 549, 566) if not side else (478, 490, 588, 606),
            [sign * 4, 0, -2],
            np.zeros(22),
        )
        for times, pressure, load in [
            ((223, 233, 251, 263), 7, 2),
            ((345, 355, 375, 385), 8, 2),
            ((483, 490, 596, 614), 14, 5.5),
            ((610, 625, 720, 743), 4, 4),
            ((737, 751, 806, 822), 9, 4.8),
        ]:
            force = A @ [-sign * pressure, 0, 0] + [0, 0, load]
            arm = [0.093, 0.161, -0.04] if side == 0 else [-0.247, 0.09, -0.04]
            preload(q, w, x, A, side, window(t, *times), force, arm)
    return q, w
