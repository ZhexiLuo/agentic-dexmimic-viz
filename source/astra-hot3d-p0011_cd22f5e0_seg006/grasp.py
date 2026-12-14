from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

ORDER = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
IDS = np.array([3, 5, 7, 8, 10, 12, 13, 14, 16, 18, 19, 20, 22, 24, 25, 26, 28, 31, 32, 33, 35])
TIPS = np.arange(4, 21, 4)
REST = np.array([1.2, 0, 0.45, 0, 0.35] + [0.45, 0, 0.7, 0.4] * 3 + [0.12, 0.45, 0, 0.65, 0.45])


def quat(r):
    return r.as_quat(scalar_first=True)


def rotation(q):
    return R.from_quat(q, scalar_first=True)


class Scene:
    def __init__(self, path):
        self.task = h2r_io.load_task(path)
        self.model = mj.MjModel.from_xml_path(str(Path(path) / "scene.xml"))
        self.data = mj.MjData(self.model)
        self.p, q = self.task.demo.part_pose("target")
        self.rot = rotation(q)
        self.hand = np.array([self.task.demo.hands[s].joints_m[:, ORDER] for s in ("left", "right")])
        self.local = np.einsum("htij,tjk->htik", self.hand - self.p[:, None], self.rot.as_matrix())
        self.bounds = self.model.jnt_range[2:24].copy().T
        self.obj = self.data.qpos[:7].copy()
        self.data.qpos[:7] = [0, 0, 1, 1, 0, 0, 0]

    def forward(self, h, x):
        m, d = self.model, self.data
        q = d.qpos[7:].reshape(2, 29)[h]
        q[:3] = x[:3] + [0, 0, 1]
        q[3:7] = quat(R.from_rotvec(x[3:6]))
        q[7:] = x[6:]
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        return d.xpos[IDS + 34 * h] - [0, 0, 1]

    def jac(self, h, bid, pos):
        j = np.empty((3, self.model.nv))
        mj.mj_jac(self.model, self.data, j, None, pos, bid)
        return j[:, 6:].reshape(3, 2, 28)[:, h].copy()

    def seed(self, h, target):
        a = self.forward(h, np.r_[np.zeros(6), REST])
        ids = [0, 1, 5, 9, 13, 17, 4, 8, 12, 16, 20]
        u, v = a[ids], target[ids]
        r = R.align_vectors(v - v.mean(0), u - u.mean(0))[0]
        return np.r_[v.mean(0) - r.apply(u.mean(0)), r.as_rotvec(), REST]

    def solve(
        self, h, target, seed=None, weights=None, reg=None, contacts=(), avoid=False, ground=False, steps=50
    ):
        m, d = self.model, self.data
        if seed is None:
            seed = self.seed(h, target)
        if weights is None:
            weights = np.ones(21)
            weights[TIPS] = 2.5
        if reg is None:
            reg = np.r_[[0.1] * 3, [0.008] * 3, [0.006] * 22]
        limits = np.c_[np.array([[-np.inf] * 6, [np.inf] * 6]), self.bounds + np.array([[0.0001], [-0.0001]])]
        seed = seed.clip(*limits)
        # Geom IDs follow the two identical 54-geom hand blocks of this scene.
        offset = 54 * h
        other = 1 - h
        d.qpos[7:].reshape(2, 29)[other, :3] = [1, 0, 1]
        if avoid:
            m.geom_margin[28 + offset : 82 + offset] = 0.002

        def objective(x):
            nonlocal derivative
            point = self.forward(h, x)
            J = np.array([self.jac(h, i, d.xpos[i]) for i in IDS + 34 * h])
            res = [((point - target) * weights[:, None]).ravel(), (x - seed) * reg]
            jac = [(J * weights[:, None, None]).reshape(-1, 28), np.diag(reg)]
            if avoid:
                mj.mj_fwdPosition(m, d)
                vals = np.zeros(m.ngeom)
                dirs = np.zeros((m.ngeom, 28))
                for c in d.contact:
                    i, j = c.geom
                    if j < i:
                        i, j = j, i
                    if j < 28 or i < 4:
                        continue
                    gap = c.dist - (0 if i < 28 else 0.0005)
                    if gap < vals[j]:
                        vals[j] = gap
                        dirs[j] = (c.frame[:3] if j == c.geom[1] else -c.frame[:3]) @ (
                            self.jac(h, m.geom_bodyid[j], c.pos) - self.jac(h, m.geom_bodyid[i], c.pos)
                        )
                res.append(vals * 9)
                jac.append(dirs * 9)
                for g, parts, depth, w in contacts:
                    dist, vec, idx = self.closest(h, g, parts)
                    res.append([(dist - depth) * w])
                    jac.append([vec @ self.jac(h, m.geom_bodyid[idx], self.near) * w])
            if ground:
                bound = np.array([-1e3, 0, 0, 0.008, 0.009] + [0.012, 0.013, 0.012, 0.013] * 4)
                res.append(10 * np.minimum(point[:, 1] - bound, 0))
                jac.append(10 * J[:, 1] * (point[:, 1] < bound)[:, None])
            derivative = np.vstack(jac)
            # Convert local angular Jacobians to rotation-vector derivatives.
            v = x[3:6]
            a = np.linalg.norm(v)
            if a > 1e-8:
                X = np.cross(np.eye(3), v)
                derivative[:, 3:6] = derivative[:, 3:6] @ (
                    np.eye(3) - (1 - np.cos(a)) / a**2 * X + (a - np.sin(a)) / a**3 * (X @ X)
                )
            return np.concatenate(res)

        derivative = None
        result = least_squares(
            objective, seed, jac=lambda x: derivative, bounds=limits, max_nfev=steps, ftol=1.0e-7
        )
        m.geom_margin[28 + offset : 82 + offset] = 0
        return result.x

    def closest(self, h, geoms, parts):
        m, d = self.model, self.data
        line = np.empty(6)
        best = 1
        for g in geoms:
            for i in parts:
                j = g + 54 * h
                dist = mj.mj_geomDistance(m, d, i, j, 0.15, line)
                if dist < best:
                    best = dist
                    self.near = line[3:].copy()
                    normal = (line[3:] - line[:3]) / dist
                    idx = j
        return best, normal, idx


def grasp(s, h):
    if h == 0:
        target = s.local[0, [7, 15, 25, 35, 100, 150, 165]].mean(0)
        target[0] = [-0.045, 0.018, -0.121]
        target[TIPS] = (
            np.array([[-39, 54, -21], [48, 78, 21], [43, 55, 29], [42, 33, 29], [43, 14, 18]]) * 0.001
        )
        contacts = [([37, 39], [8, 13, 16], 0, 14)] + [
            ([i, i + 2], range(8, 28), 0, 9) for i in [47, 57, 67, 79]
        ]
    else:
        target = s.local[1, 170:191].mean(0)
        target[TIPS] = (
            np.array([[-51, 59, -12], [-53, 79, 20], [-50, 57, 21], [-53, 35, 21], [-65, 15, 12]]) * 0.001
        )
        contacts = [([37, 39], [4, 5, 6], 0, 14)] + [([i, i + 2], range(4, 7), 0, 12) for i in [47, 57, 67]]
    seed = None
    if not h:
        seed = np.r_[
            -0.046, 0.03, -0.117, (R.from_euler("y", 0.87) * R.from_euler("z", np.pi)).as_rotvec(), REST
        ]
    x = s.solve(h, target, seed, ground=h == 0)
    x = s.solve(h, target, x, contacts=contacts, avoid=True, steps=90, ground=h == 0)
    return x, contacts
