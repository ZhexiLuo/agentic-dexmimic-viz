import mujoco as mj
import numpy as np
from ik import CONTACTS, MANO, Hand, grasp, quat, rot
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


def spread(hand: Hand, x: np.ndarray) -> np.ndarray:
    hand.points(x)
    m, d = hand.model, hand.data
    mj.mj_comPos(m, d)
    jac = np.zeros((3, m.nv))
    force = np.zeros(m.nv)
    # Map unit radial pad forces to spring deflections through the point Jacobian.
    for i, radial in CONTACTS:
        direction = np.array([*radial, 0.0])
        b = hand.ids[i]
        v = hand.surface(b)
        point = v[(v @ direction - 2 * np.maximum(0, v[:, 2] - 0.018)).argmax()]
        mj.mj_jac(m, d, jac, None, point, b)
        force += jac.T @ direction
    return force[-22:] / m.actuator_gainprm[-22:, 0]


def smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    return gaussian_filter1d(x, sigma, axis=0, mode="nearest")


def ramp(t, a, b):
    s = np.clip((t - a) / (b - a), 0.0, 1.0)
    return s * s * (3 - 2 * s)


def right(hand: Hand, demo, strength=8.5) -> np.ndarray:
    p, q = demo.part_pose(demo.part_order[-1])
    r = rot(q) * rot(q[0]).inv()
    j = demo.hands["right"].joints_m[:, MANO]
    x = grasp(hand, r[50].inv().apply(j[50] - p[50]))
    t = np.arange(len(j))
    squeeze = ramp(t, 12, 24) - ramp(t, 111, 120)
    height = 0.052 * (1 - ramp(t, 0, 11)) + 0.047 * ramp(t, 118, 131)
    carry = ramp(t, 32, 49) - ramp(t, 94, 109)
    lift = ramp(t, 26, 39) - ramp(t, 96, 110)
    offset = np.column_stack(
        (-0.009 * lift, 0.010 * lift, 0.005 + height + 0.004 * lift)
    )
    angles = r.as_rotvec() * ramp(t, 28, 49)[:, None]
    angles[:, 2] -= 0.17 * carry
    angles[:, 1] += 0.10 * carry
    a = Rotation.from_rotvec(angles)
    wrist = p + offset + a.apply(x[:3])
    ori = (a * Rotation.from_rotvec(x[3:6])).as_rotvec()
    # Unwrap at pi so the wrist spline follows a continuous rotation.
    flip = (ori @ x[3:6]) < 0
    ori[flip] *= 1 - 2 * np.pi / np.linalg.norm(ori[flip], axis=1, keepdims=True)
    fingers = x[6:] + squeeze[:, None] * strength * spread(hand, x)
    path = np.column_stack((wrist, ori, fingers))
    # Blend back to unconstrained hand tracking as the fingers clear the roll.
    prev = path[130].copy()
    for i in range(119, len(j)):
        prev = hand.fit(j[i], prev, steps=9)
        path[i] += ramp(i, 119, 132) * (prev - path[i])
    start = hand.fit(j[0], path[0], steps=12)
    path[:11] += (1 - ramp(t[:11], 0, 10))[:, None] * (start - path[0])
    return path


def left(hand: Hand, demo) -> np.ndarray:
    j = demo.hands["left"].joints_m[:, MANO]
    x = hand.fit(j[20])
    path = np.tile(x, (len(j), 1))
    path[:, :3] += j[:, 16:21].mean(1) - j[20, 16:21].mean(0) + [0, -0.005, 0.014]
    return path


def commands(path: np.ndarray, hand: Hand) -> np.ndarray:
    m = hand.model
    t = np.arange(len(path))
    s = CubicSpline(t / 30, smooth(path, 1.65))
    dt = m.opt.timestep
    ts = np.arange(10 * (len(t) - 1) + 1) * dt
    # Lead the delayed command and invert the nominal second-order wrist servo.
    u = ts + 0.011
    x = s(u)
    v = s(u, 1)
    acc = s(u, 2)
    p = x[:, :3] + v[:, :3] * 0.208 + acc[:, :3] * 0.0108
    r = Rotation.from_rotvec(x[:, 3:6])

    def velocity(t):
        a, b = [Rotation.from_rotvec(s(t + h)[:, 3:6]) for h in (-dt / 2, dt / 2)]
        return (a.inv() * b).as_rotvec() / dt

    w = velocity(u)
    dw = (velocity(u + dt) - velocity(u - dt)) / (2 * dt)
    q = quat(r * Rotation.from_rotvec(0.203 * w + 0.0103 * dw))
    f = np.clip(x[:, 6:] + 0.043 * v[:, 6:], *hand.bounds)
    hand.points(s(0))
    return np.vstack((hand.q, np.column_stack((p, q, f))))
