import mujoco as mj
import numpy as np
from grasp import Hand, Rotation, quat, rotation
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import lsq_linear


def preload(hand: Hand, x: np.ndarray, touch, force: float) -> np.ndarray:
    """Balance four normal loads and map their torques to joint setpoints."""
    m, d = hand.m, hand.d
    hand.fk(x)
    forces = []
    torques = []
    for a, b in touch:
        seg = np.empty(6)
        dist = mj.mj_geomDistance(m, d, a, b, 0.15, seg)
        n = (seg[3:] - seg[:3]) / dist
        pt = (seg[3:] + seg[:3]) / 2
        forces.append(np.r_[n, np.cross(pt - hand.op[0], n) * 40])
        J = np.zeros((3, m.nv))
        mj.mj_jac(m, d, J, None, pt, m.geom_bodyid[b])
        torques.append(-n @ J[:, -22:])
    f = np.array(forces).T
    loads = lsq_linear(
        np.vstack([f, 0.3 * np.eye(len(touch))]),
        np.r_[np.zeros(6), np.ones(len(touch)) * 0.3 * force],
        bounds=(0.4 * force, 2 * force),
    ).x
    tau = loads @ torques
    return np.clip(
        x[7:]
        + (tau + np.sign(tau) * m.dof_frictionloss[-22:] * 0.5)
        / m.actuator_gainprm[-22:, 0],
        *hand.bounds,
    )


def setup(task):
    left, right = (Hand(task, side) for side in ["left", "right"])
    y = left.solve(left.initial(), left.target.mean(0))
    y[:3] += [-0.003, 0, 0.004]
    # Spoon handle against thumb pad, proximal index, index pad and distal middle.
    touch = [(34, 134), (34, 138), (34, 144), (37, 152)]
    target = right.ref.mean(0)
    x = right.solve(right.initial(), target)
    x = right.solve(
        x, target, [(a, b, -0.35) for a, b in touch], clearance=-0.12, weight=2.0
    )
    ctrl = preload(right, x, touch, 2.3)
    return left, right, y, x, ctrl


def smooth(v, s):
    return gaussian_filter1d(v, s, axis=0, mode="nearest")


def path(hand: Hand, x: np.ndarray) -> tuple[np.ndarray, Rotation]:
    k = np.arange(len(hand.op))
    p = hand.fk(x)
    rel = hand.orot * hand.orot[0].inv()
    # Raise the grasp at the two cup visits and the final bowl sweep.
    height = np.interp(
        k,
        [0, 60, 90, 305, 330, 430, 460, 560, 590, 690, 725],
        [0, 0, 0.017, 0.017, 0, 0, 0.017, 0.017, 0.014, 0.014, 0],
    )
    center = hand.op + rel.apply(p[4::4].mean(0) - hand.op[0])
    center += 0.72 * (hand.target[:, 4::4].mean(1) - center)
    center[:, 2] += height
    center[:10] = p[4::4].mean(0)
    r = Rotation.from_matrix(smooth(rel.as_matrix(), 2.7))
    wrist = smooth(center, 2.0) + r.apply(x[:3] - p[4::4].mean(0))
    return wrist, r * rotation(x[3:7])


def servo(t: np.ndarray, pos: np.ndarray, rot: Rotation) -> np.ndarray:
    """Invert a nominal second-order wrist servo before resampling at 60 Hz."""
    dt = 1 / 30
    v = np.gradient(pos, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    w = (rot[1:] * rot[:-1].inv()).as_rotvec() / dt
    w = np.vstack([w[0], (w[1:] + w[:-1]) / 2, w[-1]])
    alpha = np.gradient(w, dt, axis=0)
    target = pos + 0.208 * v + 0.0108 * a
    spin = 0.203 * w + 0.0105 * alpha
    angles = Rotation.from_rotvec(spin) * rot
    grid = np.arange(len(pos)) * dt
    q = quat(angles)
    q[1:] *= np.cumprod(np.sign(np.sum(q[1:] * q[:-1], axis=1)))[:, None]
    q = CubicSpline(grid, q)(t)
    return np.c_[CubicSpline(grid, target)(t), quat(rotation(q))]


def plan(task, period: float) -> tuple[np.ndarray, np.ndarray]:
    left, right, y, x, ctrl = setup(task)
    n = round(task.demo.time_s[-1] / period)
    ts = np.arange(n) * period + period / 2 + 0.008
    commands = np.tile(np.r_[y, x], (n, 1))
    commands[:, -22:] = ctrl
    commands[:, 29:36] = servo(ts, *path(right, x))
    commands[:, :3] += CubicSpline(
        task.demo.time_s, smooth(left.target.mean(1), 5) - left.target.mean(1)[0]
    )(ts)
    return np.r_[y, x], commands
