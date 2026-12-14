import numpy as np
from ik import BODIES, TIPS, Scene, rot
from scipy.spatial.transform import Rotation as R

# Opposed distal links, desired pad centers in object millimeters and normal loads in newtons.
PADS = [
    {0: ([1, 68, 10], 6), 1: ([10, -9, 1], 2.4), 2: ([-8, -9, 16], 3.6)},
    {0: ([-25, 68, -12], 6), 2: ([-22, -9, -23], 3.8), 3: ([-29, -9, -2], 2.2)},
    {0: ([-2, 35, -42], 7), 1: ([4, 24, 36], 3), 2: ([-17, 41, 36], 4)},
]
CENTER = np.array([-0.010, 0.029, -0.002])
HALF = np.array([0.029, 0.029, 0.029])


def meshes(a: Scene, s: int) -> dict:
    m = a.m
    out = {}
    for i in np.flatnonzero(m.geom_contype):
        b = m.geom_bodyid[i]
        if not 3 <= b - 34 * s <= 35:
            continue
        j = m.geom_dataid[i]
        v = m.mesh_vert[m.mesh_vertadr[j] : m.mesh_vertadr[j] + m.mesh_vertnum[j]]
        out.setdefault(b, []).append(rot(m.geom_quat[i]).apply(v) + m.geom_pos[i])
    return {b: np.vstack(v) for b, v in out.items()}


def normals(k: int, f: int) -> np.ndarray:
    return np.array([0.0, 1.0, 0.0] if k < 2 else [0.0, 0.0, -1.0]) * (1 if f == 0 else -1)


def constraints(a: Scene, s: int, k: int, mesh: dict, pads: dict):
    for b, vertices in mesh.items():
        v = vertices @ a.d.xmat[b].reshape(3, 3).T + a.d.xpos[b]
        if b in pads:
            f, point, _ = pads[b]
            n = normals(k, f)
            p = v[np.argmin(v @ n)]
            gap = (p - CENTER) @ n - HALF @ abs(n)
            yield n @ a.derivative(s, b, p), -gap, 20.0
            mid = a.d.xpos[b] * 0.36 + a.d.xpos[b + 2] * 0.64
            for j in np.flatnonzero(n == 0):
                yield a.derivative(s, b, mid)[j], point[j] * 0.001 - mid[j], 6.0
        else:
            dirs = np.vstack((np.eye(3), -np.eye(3)))
            dist = (v - CENTER) @ dirs.T - HALF @ abs(dirs.T)
            j = dist.min(0).argmax()
            p = dist[:, j].argmin()
            if dist[p, j] < 0.002:
                yield dirs[j] @ a.derivative(s, b, v[p]), 0.002 - dist[p, j], 8.0
        if k != 1:
            j = v[:, 0].argmin()
            if v[j, 0] < -0.034:
                yield a.derivative(s, b, v[j])[0], -0.034 - v[j, 0], 8.0


def bounded(mat: np.ndarray, rhs: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Solve a damped least-squares step, fixing saturated joints in turn."""
    h = mat.T @ mat + np.eye(28) * 0.012**2
    g = mat.T @ rhs
    step = np.linalg.solve(h, g)
    for _ in range(8):
        j = np.where((step < lo) | (step > hi))[0]
        if not len(j):
            break
        bound = step.clip(lo, hi)[j]
        g -= h[:, j] @ bound
        h[j] = h[:, j] = 0
        h[j, j] = 1
        g[j] = bound
        step = np.linalg.solve(h, g)
    return step


def grasp(a: Scene, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Solve one of the three object-relative grasps and map pad loads to joint biases."""
    s = int(k != 1)
    g = a.local[s, [10, 34, 58][k]].copy()
    if k == 2:
        g[13:] = a.local[s, 70, 13:]
        g[16] = [-0.019, 0.086, 0.004]
        g[20] = [-0.011, 0.104, -0.018]
    w = np.ones(21)
    w[TIPS] = 2
    x = a.solve(s, g, w)
    mesh = meshes(a, s)
    pads = {BODIES[TIPS[f]] - 2 + 34 * s: (f, p, l) for f, (p, l) in PADS[k].items()}
    init = a.initialize(s, g)
    lo, hi = a.lo.copy(), a.hi.copy()
    if k == 2:
        hi[1] = 0.26
        lo[6] = -0.32
    for _ in range(65):
        y = a.fk(s, x)
        jac = np.vstack([a.derivative(s, b, v) for b, v in zip(BODIES + 34 * s, y)])
        rows, gaps, c = map(np.array, zip(*constraints(a, s, k, mesh, pads)))
        mat = np.vstack((jac * w.repeat(3)[:, None], rows * c[:, None], 0.008 * np.eye(28)[6:]))
        rhs = np.r_[((g - y) * w[:, None]).ravel(), gaps * c, 0.008 * (init[6:] - x[6:])]
        dx = bounded(mat, rhs, np.r_[[-np.inf] * 6, lo - x[6:]], np.r_[[np.inf] * 6, hi - x[6:]])
        dx *= 0.44 / max(1, abs(dx[3:]).max() / 0.45)
        x[:3] += dx[:3]
        x[3:6] = (R.from_rotvec(x[3:6]) * R.from_rotvec(dx[3:6])).as_rotvec()
        x[6:] += dx[6:]
    a.fk(s, x)
    torque = np.zeros(22)
    for b, (f, point, load) in pads.items():
        torque -= load * normals(k, f) @ a.derivative(s, b, np.array(point) * 0.001)[:, 6:]
    return x, torque / a.m.actuator_gainprm[:22, 0]
