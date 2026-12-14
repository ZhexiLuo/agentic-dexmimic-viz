from pathlib import Path

import numpy as np
from ik import Hand, R, quat, rot
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import RotationSpline, Slerp


def fit(a: Hand, j: np.ndarray) -> np.ndarray:
    straight = a.fk(np.r_[[0, 0, 0, 1, 0, 0, 0], np.zeros(22)])
    r = R.align_vectors(j[1:] - j[0], straight[1:])[0]
    return a.solve(np.r_[j[0], quat(r), np.zeros(22)], j, np.r_[np.ones(16), np.full(5, 3)])


def limits(a, b):
    if max(a, b) <= 2:
        return None
    if min(a, b) == 0:
        return 0.002
    return 0.0006 if min(a, b) <= 2 else -0.0004


def place(x, p, r):
    return np.r_[p + r.apply(x[:3]), quat(r * rot(x[3:7])), x[7:]]


def right(a: Hand) -> np.ndarray:
    """Use a three-point pinch on opposite sides of the lightweight block."""
    j = a.local[100].copy()
    x = fit(a, j)
    j[16:] = np.array([[-64, -4, -18], [-6, -41, 13], [25, -42, 14], [65, -4, 8], [65, -4, -52]]) * 0.001
    p, r = a.p[0], a.r[0]
    a.d.qpos[:7] = [1, 0, 1, 1, 0, 0, 0]
    x = a.solve(place(x, p, r), p + r.apply(j), np.r_[np.ones(16), [4, 2, 2, 4, 4]], 0.008, limits)
    x = place(x, -r.inv().apply(p), r.inv())
    a.fk(x)
    squeeze = sum(
        a.point_jac(a.d.xpos[b], b)[0, 6:].copy() * f for b, f in zip(a.ids[16:], [2.5, 0, 0, -1.4, -1.1])
    )
    q = np.stack([place(x, p, r) for p, r in zip(a.p, a.r)])
    q[:, 2] += np.interp(
        np.arange(len(q)), [0, 30, 50, 175, 205, 435, 500, 575], [0, 0, 0.004, 0.01, 0.021, 0.021, 0.006, 0]
    )
    q[:, 7:] += (
        np.interp(np.arange(len(q)), [0, 18], [0, 1])[:, None] * squeeze / a.m.actuator_gainprm[22:, 0]
    )
    return q


def approach_and_release(a: Hand) -> np.ndarray:
    """Fit the approach and use a preliminary grasp to initialize the release IK."""
    p, r = a.p[0], a.r[0]
    a.d.qpos[7:14] = [1, 0, 1, 1, 0, 0, 0]
    x = fit(a, a.h[110])
    keys = {}
    for i in [101, 92, 84, 77, 70, 63, 56, 49, 42, 35, 0]:
        j = a.h[i].copy()
        j[:, 2] = np.maximum(j[:, 2], 0.763)
        if i == 101:
            j[16:] = p + r.apply(
                np.array([[-10, -78, 36], [-48, -106, 4], [-24, -114, 1], [-3, -119, 1], [20, -142, 3]])
                * 0.001
            )
        x = a.solve(x, j, np.r_[np.ones(16), np.full(5, 3)], 0.014, limits)
        keys[i] = x
    x = keys[101]
    for i, tips in [
        (116, [[-9, -80, 9], [-45, -101, -1], [-22, -107, -2], [1, -110, -2], [21, -131, -2]]),
        (132, [[-9, -83, 7], [-43, -91, -6], [-20, -99, -8], [1, -101, -7], [23, -119, -6]]),
        (151, [[-5, -84, 9], [-38, -66, -19], [-14, -65, -20], [7, -71, -21], [25, -99, -26]]),
        (172, [[1, -84, 14], [-37, -57, -18], [-13, -54, -19], [8, -61, -18], [28, -89, -26]]),
        (240, [[1, -84, 14], [-37, -57, -18], [-13, -54, -19], [8, -61, -18], [28, -89, -26]]),
    ]:
        j = a.local[i].copy()
        j[16:] = np.array(tips) * 0.001
        p1, r1 = a.p[i].copy(), a.r[i]
        if i >= 132:
            p1[2] += 0.010 if i < 172 else 0.0
        a.d.qpos[:7] = np.r_[p1, quat(r1)]
        x = place(x, p1 - (r1 * r.inv()).apply(p), r1 * r.inv())
        x = a.solve(x, p1 + r1.apply(j), np.r_[np.ones(16), np.full(5, 4)], 0.012, limits)
        keys[i] = x
        p, r = p1, r1
    grip = place(x, -r.inv().apply(p), r.inv())
    for i in range(182, 491, 4):
        keys[i] = place(grip, a.p[i] + [0, 0, np.interp(i, [430, 465], [0, 0.017])], a.r[i])
    for i in [503, 518, 532, 545, 560, 575]:
        a.d.qpos[:7] = np.r_[a.p[i], quat(a.r[i])]
        x = a.solve(keys[max(keys)], a.h[i], np.r_[np.ones(16), np.full(5, 3)], 0.02, limits)
        keys[i] = x
    keys[25] = keys[0]
    keys[10] = keys[0]
    times = sorted(keys)
    poses = np.stack([keys[k] for k in times])
    t = np.arange(len(a.h))
    q = CubicSpline(times, poses)(t)
    q[:, 3:7] = quat(Slerp(times, rot(poses[:, 3:7]))(t))
    return q


def targets(q: np.ndarray, load: float) -> np.ndarray:
    """Invert approximate second-order wrist and first-order finger dynamics."""
    for i in range(1, len(q)):
        if q[i, 3:7] @ q[i - 1, 3:7] < 0:
            q[i, 3:7] *= -1
    q = gaussian_filter1d(q, 2, axis=0, mode="nearest")
    r = rot(q[:, 3:7])
    w = (r[1:] * r[:-1].inv()).as_rotvec() * 30
    w = np.vstack((w, w[-1]))
    vel = np.gradient(q[:, :3], axis=0) * 30
    out = q.copy()
    out[:, :3] += 0.209 * vel + 0.011 * np.gradient(vel, axis=0) * 30
    out[:, 2] += load * 9.81 / 300
    out[:, 3:7] = quat(R.from_rotvec(0.204 * w + 0.010 * np.gradient(w, axis=0) * 30) * r)
    out[:, 7:] += 0.044 * np.gradient(q[:, 7:], axis=0) * 30
    return out


def scoop(a: Hand, q: np.ndarray) -> np.ndarray:
    """Pivot about the far side of the plate, then advance three fingers under it."""
    p0, r0 = a.p[0], a.r[0]
    t = np.arange(len(q))
    a.d.qpos[7:14] = a.m.qpos0[7:14]
    keys = {}
    for i in [0, 12, 25, 35, 42, 49, 56, 63, 70, 77, 84, 92, 101, 116]:
        keys[i] = q[i]
    j = a.local[120].copy()
    j[16:] = np.array([[-10, -84, 6], [-44, -94, -2], [-21, -102, -3], [1, -104, -3], [21, -124, -3]]) * 0.001
    p = p0 + [0, 0, 0.002]
    a.d.qpos[:7] = np.r_[p, quat(r0)]
    x = a.solve(q[116], p + r0.apply(j), np.r_[np.ones(16), np.full(5, 5)], 0.018, limits)
    keys[123] = x

    def tipped(angle, y=0, yaw=0):
        rot1 = r0 * R.from_euler("zx", [yaw, -angle], degrees=True)
        shift = p + r0.apply([0, 0.069 + y * 0.001, 0]) - rot1.apply([0, 0.069, 0])
        return shift, rot1

    def repose(x, p1, r1):
        r = r1 * rot(a.d.qpos[3:7]).inv()
        y = place(x, p1 - r.apply(a.d.qpos[:3]), r)
        a.d.qpos[:7] = np.r_[p1, quat(r1)]
        return y

    for i, ang, yy, yaw, coords in [
        (133, 8, -2, 2, None),
        (142, 13, -5, 6, [[-9, -84, 9], [-42, -84, -12], [-17, -90, -14], [4, -95, -16], [24, -115, -20]]),
        (151, 14, -10, 9, [[-6, -84, 11], [-38, -67, -18], [-15, -65, -20], [6, -73, -20], [25, -97, -23]]),
        (160, 14, -16, 12, [[-3, -84, 13], [-37, -55, -19], [-13, -51, -19], [8, -57, -19], [28, -86, -22]]),
    ]:
        pp, rr = tipped(ang, yy, yaw)
        x = repose(x, pp, rr)
        if coords:
            j = a.local[i].copy()
            j[16:] = np.array(coords) * 0.001
            x = a.solve(x, pp + rr.apply(j), np.r_[np.ones(16), np.full(5, 4)], 0.018, limits)
        keys[i] = x
    pp, rr = tipped(14, -16, 12)
    grip = place(x, -rr.inv().apply(pp), rr.inv())
    for i in range(164, 493, 3):
        pp = a.p[i].copy()
        rr = a.r[i]
        if i < 173:
            pp[2] = max(0.788, pp[2])
            rr = rr * R.from_rotvec([np.interp(i, [160, 173], [-0.10, 0]), 0, 0])
        keys[i] = place(grip, pp, rr)
    for i in [503, 518, 532, 545, 560, 575]:
        keys[i] = q[i]
    times = sorted(keys)
    poses = np.stack([keys[k] for k in times])
    v = CubicSpline(times, poses, bc_type="clamped")(t)
    v[:, 3:7] = quat(RotationSpline(times, rot(poses[:, 3:7]))(t))
    return v


def control(a, v, par):
    t = np.arange(len(v))
    r0 = a.r[0]
    u = targets(v.copy(), 0)
    fy, fz, fin, fup, down, back, bump, slide, grip, press, inward, torque = par
    load = np.interp(t, [115, 133, 156, 169, 445, 480], [0, 0.15, 0.15, 0.30, 0.30, 0])

    def curve(y):
        return np.interp(t, [102, 112, 122, 132, 142, 151, 161, 172, 230, 445, 480], y)

    z = curve([0, down * 0.5, down, bump, bump, bump, slide, 0, 0, 0, 0])
    y = curve([0, 0, back, back, back, back, back * 0.6, 0, 0, 0, 0])
    u[:, :3] += np.c_[y * 0, y, z] @ r0.as_matrix().T * 0.001
    u[:, 2] += load * 9.81 / 300
    b1 = bias(a, v[122], fy, fz, fin, fup)
    b2 = bias(a, v[151], fy, fz, fin, fup)
    b3 = bias(a, v[185], inward, press, inward / 3, grip)
    u[:, 7:] += curve([0, 0.3, 1, 1, 0.6, 0, 0, 0, 0, 0, 0])[:, None] * b1
    u[:, 7:] += curve([0, 0, 0, 0, 0.4, 1, 0.3, 0, 0, 0, 0])[:, None] * b2
    u[:, 7:] += curve([0, 0, 0, 0, 0, 0, 0.7, 1, 1, 1, 0])[:, None] * b3
    turn = curve([0, 0, 0, 0, 0, 0, 0.4, 1, 1, 1, 0])
    u[:, 3:7] = quat(
        rot(u[:, 3:7])
        * R.from_rotvec(turn[:, None] * (rot(v[185, 3:7]).inv() * a.r[185]).apply([torque, 0, 0]))
    )
    return u


def force(a: Hand, q: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Map desired fingertip loads to finger setpoint offsets via J transpose."""
    a.fk(q)
    return (
        sum(a.point_jac(a.d.xpos[b], b)[:, 6:].T @ vec for b, vec in zip(a.ids[16:], f))
        / a.m.actuator_gainprm[:22, 0]
    )


def bias(a, q, y, z, inward, up):
    origin = np.zeros((5, 3))
    origin[0] = [0, -y, -z]
    origin[1:4] = [0, inward, up]
    origin[4] = [0, inward * 0.35, 0]
    return force(a, q, a.r[0].apply(origin))


def adjust(a, v, u, dx, dy, dz, endx, endy, endz, lift, ang, early):
    t = np.arange(len(u))
    tr = [0, 165, 214, 380, 425, 455, 480, 495, 509, 527, 555, 575]
    delta = np.array(
        [[0, 0, 0]] * 2
        + [[dx, dy, dz]] * 2
        + [[endx, endy, endz]] * 3
        + [[endx, endy, endz], [endx * 0.6, endy * 0.4, 1], [0, 0, 0], [0, 0, 0], [0, 0, 0]]
    )
    offset = gaussian_filter1d(np.stack([np.interp(t, tr, w) for w in delta.T], 1), 4, axis=0) * 0.001
    u[:, :3] += offset + 0.2 * np.gradient(offset, axis=0) * 30

    turn = a.r.apply(
        np.c_[np.interp(t, [160, 210, 415, 455, 494, 515], [0, ang, ang, ang * 0.6, 0, 0]), t * 0, t * 0]
    )
    roll = R.from_rotvec(turn)
    shift = roll.apply(v[:, :3] - a.h[:, 16]) - (v[:, :3] - a.h[:, 16])
    u[:, :3] += shift + 0.2 * np.gradient(shift, axis=0) * 30
    u[:, 3:7] = quat(R.from_rotvec(turn + 0.2 * np.gradient(turn, axis=0) * 30) * rot(u[:, 3:7]))
    for i in range(477, 541):
        amp = np.interp(i, [477, 496, 514, 531, 540], [0, early, lift, lift * 0.5, 0])
        force0 = np.zeros((5, 3))
        force0[0] = [0, amp * 0.5, amp]
        u[i, 7:] += force(a, v[i], force0)
    return u


def withdraw(a, v, u0, p):
    t = np.arange(len(v))
    x, y, z, lift, early, z2, retreat = p
    u = adjust(a, v, u0, -6, 7, 2, -11, 10, -3, lift, -0.06, early)
    tr = [0, 485, 495, 508, 522, 535, 551, 575]
    extra = np.array(
        [
            [0, 0, 0],
            [0, 0, 0],
            [-1, 1, 0],
            [-5, 5, z2],
            [-8, 7, z],
            [x * 0.6, y * 0.6, z],
            [x, y, z * 0.6],
            [x, y, 0],
        ]
    )
    off = gaussian_filter1d(np.stack([np.interp(t, tr, w) for w in extra.T], 1), 3, axis=0) * 0.001
    u[:, :3] += off + 0.2 * np.gradient(off, axis=0) * 30
    for i in range(492, 567):
        amp = np.interp(i, [492, 505, 526, 544, 567], [0, 0.35, 1, 0.9, 0]) * retreat
        f = np.zeros((5, 3))
        f[1:] = a.r[i].apply([0, -amp, -0.3 * amp])
        u[i, 7:] += force(a, v[i], f)
    return u


PINCH = [
    13.0,
    5.359954661695952,
    2.457045674396837,
    -0.9966524388781441,
    -8.954284085438426,
    -0.99877725395716,
    4.993895332424326,
    -5.370497846222242,
    3.0005909646329365,
    8.77114052122757,
    4.124590858682323,
    -0.08501012074877058,
]
EXIT = (5, 15, 6, 13, 7, 7, 3)


def build(path: Path) -> tuple[np.ndarray, np.ndarray]:
    a, b = Hand(path, "left"), Hand(path, "right")
    plate, block = scoop(a, approach_and_release(a)), right(b)
    plate_targets = withdraw(a, plate, control(a, plate, PINCH), EXIT)
    u = np.hstack([plate_targets, targets(block.copy(), 0.025)])
    initial = np.r_[plate[0], block[0]].reshape(2, 29)
    initial[:, 7:] = np.clip(initial[:, 7:], *a.bounds)
    return initial.ravel(), u
