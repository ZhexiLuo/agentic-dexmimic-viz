import numpy as np
from grasp import Grasp, tips
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import RotationSpline


def offsets(local, xyz, rad=0.36, tr=0.036, power=4, reg=0.02):
    def value(v):
        u = v.reshape(-1, 6)
        delta = u[:, :3]
        angle = u[:, 3:] / 0.07
        rot = R.from_rotvec(angle)
        pts = xyz @ rot.as_matrix().transpose(0, 2, 1)
        diff = pts + delta[:, None] - local
        dist = np.sqrt((diff**2).sum(-1) + 1e-6)
        d = dist.mean(1) / 0.04
        e = dist[:, tips].mean(1) / 0.03
        w = np.repeat(((d ** (power - 1)) / (21 * 0.04))[:, None], 21, axis=1)
        w[:, tips] += ((e ** (power - 1)) / (5 * 0.03))[:, None]
        grad = diff * (w / dist)[:, :, None]
        rotgrad = np.cross(pts, grad).sum(1)
        theta = np.linalg.norm(angle, axis=1, keepdims=True) + 1e-10
        axis = angle / theta
        z = np.cross(axis, rotgrad)
        rg = (
            rotgrad
            - (1 - np.cos(theta)) / theta * z
            + (1 - np.sin(theta) / theta) * np.cross(axis, z)
        ) / 0.07
        loss = (d**power + e**power).sum() / power
        g = np.column_stack((grad.sum(1), rg))
        for sl, limit in [(slice(3), tr), (slice(3, 6), rad * 0.07)]:
            x = u[:, sl] / limit
            m = np.linalg.norm(x, axis=1)
            loss += np.sum(m**12 / 12 + reg * m * m / 2)
            g[:, sl] += (m**10 + reg)[:, None] * x / limit
        return loss, g.flatten()

    result = minimize(
        value,
        np.zeros((len(local), 6)).ravel(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 180},
    )
    u = result.x.reshape(-1, 6)
    return u[:, :3], R.from_rotvec(u[:, 3:] / 0.07)


def smooth(x, sigma):
    return gaussian_filter1d(x, sigma, axis=0, mode="nearest")


def plan(task):
    g = Grasp(task)
    q = g.solve()
    fingers = g.squeeze(q)
    delta, turn = offsets(g.local, g.positions(q), 0.28, 0.032, 6)
    ramp = np.clip(np.arange(len(delta)) / 8, 0, 1)[:, None]
    p = g.p + g.r.apply(delta) * ramp
    r = g.r * R.from_rotvec(turn.as_rotvec() * ramp)
    time = task.demo.time_s
    times = np.arange(round(time[-1] * 300) + 1) / 300
    rot = R.from_quat(smooth(r.as_quat(), 1.75))
    pw = smooth(p, 2) + rot.apply(q[:3])
    rw = rot * R.from_rotvec(q[3:6])
    pos = CubicSpline(time, pw)
    orient = RotationSpline(time, rw)
    t = times + 0.010
    target = pos(t) + 62.43 / 300 * pos(t, 1) + 3.3 / 300 * pos(t, 2)
    target[:, 2] += 0.002
    angle = orient(t, 1) * 4.07 / 20 + orient(t, 2) * 0.205 / 20
    wrist = orient(t) * R.from_rotvec(angle)
    start = np.r_[
        p[0] + r[0].apply(q[:3]),
        (r[0] * R.from_rotvec(q[3:6])).as_quat(scalar_first=True),
        q[6:],
    ]
    return start, np.column_stack(
        (target, wrist.as_quat(scalar_first=True), np.tile(fingers, (len(t), 1)))
    )
