"""Object-frame grasp fitting and wrist wrench feedforward."""

import h2r_io
import mujoco as mj
import numpy as np
from ik import BODIES, ORDER, bounded_step, quat, rot, smooth
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as R

AXIS = R.from_euler("z", -52, degrees=True)
CORNER = np.array([-0.174, -0.066, 0])


def ramp(t: np.ndarray, start: int, end: int) -> np.ndarray:
    u = np.clip((t - start) / (end - start), 0, 1)
    return u * u * (3 - 2 * u)


def blend(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    out = x + (y - x) * w[:, None]
    r = rot(x[:, 3:7])
    out[:, 3:7] = quat(r * R.from_rotvec((r.inv() * rot(y[:, 3:7])).as_rotvec() * w[:, None]))
    return out


def contacts(m: mj.MjModel, d: mj.MjData) -> tuple[list, list]:
    rows, distances = [], []
    tmp = np.empty((3, m.nv))
    for c in d.contact:
        b1, b2 = m.geom_bodyid[c.geom]
        if b1 == 0 or max(b1, b2) < 3 or max(b1, b2) >= 37:
            continue
        mj.mj_jac(m, d, tmp, None, c.pos, b2)
        vec = c.frame[:3] @ tmp
        mj.mj_jac(m, d, tmp, None, c.pos, b1)
        vec -= c.frame[:3] @ tmp
        rows.append(vec[7:35] * 5)
        distances.append(-5 * c.dist)
    return rows, distances


def fit_grasp(m: mj.MjModel, goal: np.ndarray) -> np.ndarray:
    d = mj.MjData(m)
    d.qpos[:7] = np.r_[AXIS.inv().apply(-CORNER), quat(AXIS.inv())]
    q = d.qpos[8:37]
    q[:3] = [0.1, -0.05, -0.03]
    q[3:7] = quat(R.from_matrix([[0, 0, -1], [1, 0, 0], [0, -1, 0]]))
    q[7:] = [1.5, 0.1, 0.9, 0, 0.1] + [0.6, 0, 1, 0.2] * 3 + [0, 0.6, 0, 0.7, 0.2]
    initial = q.copy()
    lo, hi = m.jnt_range[3:25].T
    goal[3:5] = [[0.122, 0.005, -0.027], [0.121, 0.034, -0.034]]
    goal[[8, 12, 16, 20], 0] = -0.009
    goal[[8, 12, 16, 20], 1] = [0.024, 0.045, 0.043, 0.025]
    jac = np.zeros((21, 3, m.nv))
    weights = np.ones((21, 1))
    weights[4::4] = 3
    reg = np.repeat([0.4, 0.048, 0.009], [3, 3, 22]) ** 2
    for _ in range(60):
        mj.mj_forward(m, d)
        for k, b in enumerate(BODIES):
            mj.mj_jacBody(m, d, jac[k], None, b)
        a = (jac[:, :, 7:35] * weights[:, :, None]).reshape(-1, 28)
        diff = ((goal - d.xpos[BODIES]) * weights).ravel()
        rows, distances = contacts(m, d)
        a = np.vstack([a, *rows])
        diff = np.concatenate([diff, distances])
        g = (
            a.T @ diff
            + reg
            * np.r_[
                initial[:3] - q[:3],
                (rot(q[3:7]).inv() * rot(initial[3:7])).as_rotvec(),
                initial[7:] - q[7:],
            ]
        )
        h = a.T @ a + np.diag(reg + np.repeat([0.7, 0.09, 0.028], [3, 3, 22]) ** 2)
        dx = bounded_step(h, g, np.r_[np.full(6, -0.2), lo - q[7:]], np.r_[np.full(6, 0.2), hi - q[7:]])
        q[:3] += dx[:3] * 0.65
        mj.mju_quatIntegrate(q[3:7], dx[3:6], 0.65)
        q[7:] += dx[6:] * 0.65
    return q.copy()


def carry(task: h2r_io.Task, path: np.ndarray) -> np.ndarray:
    m = mj.MjModel.from_xml_path(str(task.scene_xml))
    p, r = task.demo.part_pose("bottom")
    orientation = rot(r)
    frame = orientation * AXIS
    origin = p + orientation.apply(CORNER)
    t = np.arange(len(p))
    points = task.demo.hands["left"].joints_m[165, ORDER]
    goal = AXIS.inv().apply(orientation[165].inv().apply(points - p[165]) - CORNER)
    left = fit_grasp(m, goal)
    q = path.copy()
    approach = 1 - ramp(t, 37, 48) + 1.4 * ramp(t, 533, 548) + 5 * ramp(t, 592, 606)
    q[:, 0, :3] = (
        origin
        + frame.apply(left[:3])
        + frame.apply(np.c_[0 * t, -0.008 * approach, 0.022 * (1 - ramp(t, 113, 131))])
    )
    q[:, 0, 3:7] = quat(frame * rot(left[3:7]))
    opening = np.array([-0.1, 0, 0.38, 0, 0] + [0, 0, 0.22, 0] * 3 + [0, 0, 0, 0.23, 0])
    q[:, 0, 7:] = left[7:] - (1 - ramp(t, 38, 52) + ramp(t, 535, 550))[:, None] * opening
    q[:, 0] = blend(path[:, 0], q[:, 0], ramp(t, 34, 46) * (1 - ramp(t, 601, 613)))
    brace = R.from_matrix([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    q[:, 1, :3] = (
        origin
        + frame.apply([0.094, 0.262, -0.114])
        + frame.apply([0, 0.075, 0]) * (1 - ramp(t, 122, 133) + ramp(t, 534, 545))[:, None]
    )
    q[:, 1, 3:7] = quat(frame * brace)
    q[:, 1, 7:] = [0.42, -0.25, 0.15, 0, 0.25] + [0.12, 0, 0.4, 0.25] * 3 + [0, 0.12, 0, 0.4, 0.2]
    q[:, 1] = blend(path[:, 1], q[:, 1], ramp(t, 115, 126) * (1 - ramp(t, 544, 558)))
    arc = ramp(t, 110, 118) * (1 - ramp(t, 122, 131)) + ramp(t, 539, 548) * (1 - ramp(t, 552, 562))
    q[:, 1, :3] += frame.apply([0.148, 0.085, 0.018]) * arc[:, None]
    q = smooth(q, 1.0)
    for k in range(2):
        q[:, k, 3:7] = quat(rot(q[:, k, 3:7]))
    return q


def support(task: h2r_io.Task, q: np.ndarray, act: np.ndarray, step: int) -> None:
    p, r = task.demo.part_pose("bottom")
    orientation = rot(r)
    frame = orientation * AXIS
    origin = p + orientation.apply(CORNER)
    t = np.arange(len(p))
    s = np.arange(len(act)) * step / 10 + 0.45
    w = ramp(t, 132, 141) * (1 - ramp(t, 530, 540))
    com = p + orientation.apply([-0.04169, -0.03543, -0.01862])
    accel = np.gradient(np.gradient(smooth(com, 1.8), axis=0), axis=0) * 900
    load = (1.9 * accel + [0, 0, 18.69]) * (ramp(t, 137, 144) * (1 - ramp(t, 520, 533)))[:, None] / 2
    center = origin + frame.apply([0.055, 0.116, -0.04])
    for i, sgn in enumerate([1, -1]):
        squeeze = frame.apply([6 * sgn, 32 * sgn, 0.0]) * w[:, None]
        arm = q[:, i, :3]
        torque = (
            rot(q[:, i, 3:7]).inv().apply(np.cross(com - arm, load) + np.cross(center - arm, squeeze))
        )
        x = CubicSpline(t, np.c_[load + squeeze, torque])(s)
        act[:, i, :3] += x[:, :3] / 300
        act[:, i, 3:7] = quat(rot(act[:, i, 3:7]) * R.from_rotvec(x[:, 3:] / 20))
    close = np.array(
        [0.18, 0.18, 0.18, 0.05, 0.2] + [0.06, 0, 0.35, 0.15] * 3 + [0, 0.06, 0, 0.35, 0.15]
    )
    act[:, 0, 7:] += np.interp(s, t, w)[:, None] * close * 1.3
    hinge = -(orientation.inv() * rot(task.demo.part_pose("top")[1])).as_rotvec()[:, 2]
    lever = np.interp(s + 1, t, hinge).clip(0, 1)
    touch = np.column_stack(
        [
            0.55 + lever * 0.20,
            -0.21 + lever * 0.08,
            0 * s,
            0 * s,
            0 * s,
            0.16 + lever * 0.46,
            0 * s - 0.31,
            0.55 + lever * 0.37,
            0 * s + 0.25,
        ]
    )
    act[:, 1, 7:16] += (ramp(s, 124, 141) * (1 - ramp(s, 510, 538)))[:, None] * (
        touch - act[:, 1, 7:16]
    )


class Tracking:
    def __init__(self, task: h2r_io.Task, path: np.ndarray, step: int):
        p, r = task.demo.part_pose("bottom")
        time = np.arange(len(p))
        s = np.maximum(0, np.arange(0, len(p) - 1, step / 10) - 0.5)
        self.pos = CubicSpline(time, smooth(p, 0.9))(s)
        self.rotation = rot(CubicSpline(time, smooth(r, 0.9))(s))
        self.arm = CubicSpline(time, path[:, :, :3])(s) - self.pos[:, None, :]
        self.weight = ramp(s, 136, 145) * (1 - ramp(s, 522, 537))

    def correct(self, u: np.ndarray, k: int, body: list) -> np.ndarray:
        target = u.copy()
        dp = self.pos[k] - body[:3]
        dr = (self.rotation[k] * rot(body[3:7]).inv()).as_rotvec()
        delta = 1.1 * dp + np.cross(dr, self.arm[k]) * 0.6
        target[:, :3] += delta.clip(-0.04, 0.04) * self.weight[k]
        target[:, 3:7] = quat(
            R.from_rotvec(dr.clip(-0.3, 0.3) * 0.95 * self.weight[k]) * rot(u[:, 3:7])
        )
        return target
