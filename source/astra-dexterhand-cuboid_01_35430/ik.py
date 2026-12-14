import argparse
from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R

# Each row contains wrist xyz in decimeters, wrist rotation vector, 22 joint angles,
# object translation in decimeters and its rotation vector. All angles are radians.
parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--output", default=Path(__file__).with_name("poses.npy"))
args = parser.parse_args()
task = h2r_io.load_task(args.task)
m = mj.MjModel.from_xml_path(str(task.scene_xml))
d = mj.MjData(m)
p, q = task.demo.part_pose("cuboid")
r = R.from_quat(q, scalar_first=True)
human = task.demo.hands["left"].joints_m[
    :, [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
]
a = np.einsum("tji,tkj->tki", r.as_matrix(), human - p[:, None]) * 1000
ids = [3, 5, 7, 8, 10, 12, 13, 14, 16, 18, 19, 20, 22, 24, 25, 26, 28, 31, 32, 33, 35]
frames = np.array(
    [
        0,
        5,
        10,
        15,
        19,
        22,
        24,
        26,
        28,
        30,
        32,
        34,
        36,
        38,
        39,
        40,
        41,
        42,
        43,
        44,
        46,
        48,
        50,
        54,
        58,
        62,
        67,
        71,
        74,
        78,
        84,
        94,
        101,
        106,
        112,
        120,
        136,
        145,
        149,
        155,
        170,
        181,
        193,
        208,
        225,
        234,
        237,
        240,
        242,
        245,
        250,
        258,
        270,
        280,
        297,
        309,
        316,
        320,
        324,
        328,
        331,
        334,
        337,
        340,
        343,
        346,
        350,
        357,
        363,
        371,
        380,
        392,
        405,
        413,
        419,
        425,
        432,
        440,
        446,
        451,
        455,
        460,
        465,
        470,
        475,
        480,
        485,
        491,
        500,
        510,
        520,
        530,
        542,
        555,
        565,
        570,
        578,
        590,
        599,
    ]
)
d.qpos[36:39] = [0.5, 0.5, 1.4]
d.qpos[:7] = [0, 0, 1.1, 1, 0, 0, 0]
m.geom_margin[3:58] = 0.0005
j = np.empty((3, m.nv))


def jac(body, x):
    mj.mj_jac(m, d, j, None, x, body)
    return j[:, 6:34].copy()


def fk(u):
    d.qpos[7:10] = u[:3] * 0.1 + d.qpos[:3]
    rot = R.from_rotvec(u[3:6]) * R.from_rotvec([0, 0, np.pi])
    d.qpos[10:14] = rot.as_quat(scalar_first=True)
    d.qpos[14:36] = u[6:28]
    mj.mj_kinematics(m, d)
    mj.mj_comPos(m, d)
    mj.mj_camlight(m, d)
    mj.mj_collision(m, d)
    return (d.xpos[ids] - d.qpos[:3]) * 1000


def drot(v):
    theta = np.linalg.norm(v)
    x, y, z = v / max(theta, 1e-10)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return (
        np.eye(3)
        + skew * (1 - np.cos(theta)) / max(theta, 1e-10)
        + skew @ skew * (1 - np.sinc(theta / np.pi))
    )


verts = {}
for gid in [31, 33, 41, 43]:
    mesh = m.mesh(m.geom_dataid[gid])
    verts[gid] = m.mesh_vert[mesh.vertadr[0] : mesh.vertadr[0] + mesh.vertnum[0]].astype(float)
lock = np.array([26.0, -19.0, 0.0])


def cost(u, i, pair, anchor, reg, wall):
    """Penalize hand errors in millimeters, contact gaps and deviations from the last solution."""
    h = fk(u)
    rot = R.from_rotvec(u[31:34])
    delta = rot.apply(h) + u[28:31] * 100 - a[i]
    e = np.sqrt((delta**2).sum(1) + 4)
    e1 = e.mean()
    e2 = e[4::4].mean()
    g1 = (e1 / 40) ** 6
    g2 = (e2 / 30) ** 6
    w = np.full(21, g1 / 21 / e1)
    w[4::4] += g2 / 5 / e2
    dh = delta * (w / e)[:, None]
    grad = np.zeros(34)
    grad[:28] = np.sum([jac(b, d.xpos[b]).T @ f for b, f in zip(ids, rot.inv().apply(dh))], axis=0) * 1000
    grad[28:31] = dh.sum(0) * 100
    grad[31:34] = drot(u[31:34]).T @ np.cross(rot.apply(h), dh).sum(0)
    obj = (g1 + g2) / 6
    translation, rotation = (0.37, 0.39) if pair else (0.427, 0.411)
    for sl, limit in [(slice(28, 31), translation), (slice(31, 34), rotation)]:
        n = np.linalg.norm(u[sl])
        gap = max(0, n - limit)
        obj += 0.025 * n * n + 40 * gap**2
        grad[sl] += (0.05 + 80 * gap / max(n, 1e-7)) * u[sl]
    used = set()
    for c in d.contact:
        key = (c.geom1, c.geom2)
        if key in used:
            continue
        used.add(key)
        depth = c.dist * 1000 - 0.55 if c.geom1 != 3 or c.geom2 not in pair else c.dist * 1000 + 0.7
        if not pair and c.geom1 == 3 and c.geom2 <= 15:
            depth -= 3.0
        if depth < 0:
            obj += wall * depth**2
            grad[:28] += (
                2000
                * wall
                * depth
                * c.frame[:3]
                @ (jac(m.geom_bodyid[c.geom2], c.pos) - jac(m.geom_bodyid[c.geom1], c.pos))
            )
    for gid, sign in pair.items():
        pts = verts[gid] @ d.geom_xmat[gid].reshape(3, 3).T + (d.geom_xpos[gid] - d.qpos[:3])
        idx = np.argmin(pts[:, 1] * sign)
        x = pts[idx]
        err = (x - np.clip(x, [-0.067, 0.0034 * sign, -0.034], [0.067, 0.0034 * sign, 0.034])) * 1000
        obj += wall * (err @ err)
        grad[:28] += 2000 * wall * err @ jac(m.geom_bodyid[gid], x + d.qpos[:3])
    for k in [10, 14]:
        center = (h[k] + h[k + 1]) * 0.5
        dist = center[[0, 2]] - lock[:2]
        obj += lock[2] * dist @ dist
        grad[:28] += 2000 * lock[2] * dist @ jac(ids[k], center * 0.001 + d.qpos[:3])[[0, 2]]
    grad[:3] *= 0.1
    grad[3:6] = drot(u[3:6]).T @ d.xmat[2].reshape(3, 3) @ grad[3:6]
    obj += np.sum(reg * (u - anchor) ** 2)
    grad += 2 * reg * (u - anchor)
    return obj, grad


bounds = [(-2.2, 2.2)] * 3 + [(-3.3, 3.3)] * 3 + m.actuator_ctrlrange[:22].tolist() + [(-0.5, 0.5)] * 6


def optimize(u, i, pair, free, reg=0, steps=160, wall=0.012):
    def loss(v):
        x = u.copy()
        x[free] = v
        f, g = cost(x, i, pair, u, reg, wall)
        return f, g[free]

    opt = minimize(
        loss,
        u[free],
        method="L-BFGS-B",
        jac=True,
        bounds=[bounds[k] for k in free],
        options={"maxiter": steps, "ftol": 1e-10, "maxcor": 25},
    )
    sol = u.copy()
    sol[free] = opt.x
    return sol


def expand(path, knots=frames):
    x = np.arange(len(p))
    raw = np.array([np.interp(x, knots, col) for col in path.T]).T
    v = gaussian_filter1d(raw, 1.25, axis=0, mode="nearest")
    v[:6] += (raw[0] - v[0]) * np.linspace(1, 0, 6)[:, None]
    return v


def pivot(u, phi):
    x = u.copy()
    h = fk(u)
    center = h[[9, 13]].mean(0)
    # FE axis points to negative object y in the neutral pose.
    x[3:6] = (R.from_rotvec(u[3:6]) * R.from_rotvec([0, phi, 0])).as_rotvec()
    x[[15, 19]] += phi
    h2 = fk(x)
    x[:3] += (center - h2[[9, 13]].mean(0)) * 0.01
    return x


free = [*range(6, 15), *range(23, 34)]


def constrained(u, rot):
    path = []
    for i in frames:
        z = pivot(u, rot[i])
        if i > 0:
            z[free] = path[-1][free]
            z = optimize(z, i, {}, free, 0.012, 60, 0.0012)
        path.append(z)
    return expand(np.array(path))


def warm_start():
    # First fit the scissor contacts, then walk back from the settled posture.
    pair = {31: 1, 41: -1}
    u = np.r_[
        0.8,
        -0.45,
        -1.5,
        -0.35,
        -0.25,
        1.5,
        1.8,
        0.23,
        0.25,
        0,
        0.2,
        0.2,
        0.06,
        0.5,
        0.25,
        0.12,
        -0.045,
        0.45,
        0.05,
        0.03,
        0.045,
        0.1,
        0.05,
        0.1,
        -0.13,
        0.05,
        0.3,
        0.25,
        np.zeros(6),
    ]
    for wall in [0.0005, 0.015]:
        u = optimize(u, 0, pair, list(range(28)), 0.003, 300, wall)
    lock[:2] = 25, -19
    for i in [0, 20, 32, 38, 43, 50, 65]:
        moving = range(34 if i else 28)
        lock[2] = 0.0005
        u = optimize(u, i, pair, moving, 0.03, 180, 0.001)
        lock[2] = 0.001
        u = optimize(u, i, pair, moving, 0.018, 200, 0.008)
    lock[:] = 23, -13, 0.00045
    reg = np.array([0.08] * 6 + [0.035] * 22 + [0.03] * 6)
    for i in frames[frames <= 67][::-1]:
        if i == 0:
            u[28:] = 0
        moving = range(34 if i else 28)
        u = optimize(u, i, pair, moving, reg, 100, 0.001)
        u = optimize(u, i, pair, moving, reg, 80, 0.004)
    return u


def stable():
    """Fit opposing middle and ring finger pads at the first scoring frame."""
    ref = warm_start()
    lock[:] = 24, -14, 0.00015
    base = ref.copy()
    base[3:6] = [-0.15, 0.23, 0.35]
    base[15:23] = [0.41, -0.04, 0.42, 0.14, 0.48, 0.04, 0.25, 0.18]
    reg = np.zeros(34) + 0.02
    reg[3:6] = [0.5, 0.1, 0.34]
    reg[15:23] = [0.2, 1, 0.1, 0.1, 0.2, 1, 0.1, 0.1]
    initial = ref.copy()

    def loss(v):
        u = ref.copy()
        u[:28] = v
        obj, grad = cost(u, 0, {31: 1, 41: -1, 33: 1, 43: -1}, base, reg, weight)
        return obj, grad[:28]

    for weight in [0.00075, 0.002, 0.008, 0.012]:
        opt = minimize(
            loss,
            initial[:28],
            jac=True,
            bounds=bounds[:28],
            method="L-BFGS-B",
            options={"maxiter": 400, "maxcor": 30},
        )
        initial[:28] = opt.x
    return initial


u = stable()
v = constrained(
    u,
    np.interp(
        np.arange(600),
        [0, 15, 36, 60, 120, 210, 275, 380, 599],
        [0, 0.18, 0.49, 0.57, 0.64, 0.63, 0.43, 0.46, 0.46],
    ),
)
v[:, 2] += 0.086
v[99:122, 6:11] = np.stack(
    [
        np.interp(np.arange(99, 122), [99, 104, 107, 112, 115, 121], column)
        for column in np.array(
            [
                v[99, 6:11],
                [1.55, -0.34, 1.24, -0.34, 1.55],
                [1.44, -0.34, 1.39, -0.34, 1.73],
                [0.35, -0.34, 1.39, -0.34, 1.73],
                [0.07, -0.28, 1.2, 0, 1.45],
                v[121, 6:11],
            ]
        ).T
    ],
    1,
)
# Approximate wrist position (mm) and rotation vector (rad) in the object frame, from pilot rollouts.
keys = np.array(
    [
        [0, 60, -34, -143, -0.33, 0.075, 0.49],
        [7, 52, -20, -147, -0.19, 0.11, 0.33],
        [20, 38, -20, -145, -0.18, 0.25, 0.29],
        [35, 16, -21, -139, -0.18, 0.47, 0.2],
        [44, 17, -30, -137, -0.25, 0.50, 0.27],
        [60, 17, -41, -132, -0.36, 0.54, 0.32],
        [81, 18, -48, -130, -0.43, 0.56, 0.35],
        [96, 19, -47, -131, -0.42, 0.56, 0.33],
        [106, 11, -26, -135, -0.23, 0.59, 0.2],
        [115, 10, -25, -135, -0.21, 0.6, 0.15],
        [150, 11, -24, -136, -0.21, 0.59, 0.14],
        [200, 19, -26, -141, -0.22, 0.60, 0.14],
        [245, 27, -24, -147, -0.2, 0.52, 0.14],
        [290, 39, -24, -152, -0.2, 0.43, 0.15],
        [340, 42, -25, -156, -0.21, 0.43, 0.15],
        [460, 39, -27, -156, -0.23, 0.47, 0.14],
        [599, 36, -30, -156, -0.25, 0.5, 0.17],
    ]
)


def refine(v):
    """Re-fit the three free fingers and the object trajectory under estimated grasp drift."""
    guess = PchipInterpolator(keys[:, 0], keys[:, 1:])(np.arange(len(v)))
    guess[:, :3] *= 0.01
    out = []
    for i in range(0, len(v), 3):
        z = v[i].copy()
        z[:6] = guess[i]
        if i > 0:
            z[28:] = out[-1][28:]
            moving = list(range(11, 15)) + list(range(23, 34))
            if i > 122 or i < 97:
                moving += list(range(6, 11))
            z = optimize(z, i, {}, moving, 0.024, 46, 0.00032)
        out.append(z)
    result = expand(np.array(out), np.arange(0, len(v), 3))
    result[0] = v[0]
    return result


np.save(args.output, refine(v))
