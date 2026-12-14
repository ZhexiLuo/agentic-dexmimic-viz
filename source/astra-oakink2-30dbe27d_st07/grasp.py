"""Fit a pinch against a round shaft with a free wrist and articulated fingers."""

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

KEYS = np.array([4, 6, 8, 9, 11, 13, 14, 15, 17, 19, 20, 21, 23, 25, 26, 27, 29, 32, 33, 34, 36])
MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
TIPS = np.arange(4, 21, 4)
PAD = [62, 72, 82, 92, 104]
BASE = Rot.from_matrix([[1, 0, 0], [0, 0, 1], [0, -1, 0]])


def rot(q):
    return Rot.from_quat(q, scalar_first=True)


def quat(r):
    return r.as_quat(scalar_first=True)


def references(task):
    return np.stack([task.demo.hands[s].joints_m[:, MANO] for s in task.hand_sides], axis=1)


class Pinch:
    def __init__(self, task):
        self.m = m = mj.MjModel.from_xml_path(str(task.scene_xml))
        self.d = d = mj.MjData(m)
        d.qpos[:14] = [0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0]
        self.geoms = np.where((m.geom_group == 3) & (m.geom_bodyid >= 4) & (m.geom_bodyid < 37))[0]
        self.jac = np.zeros((3, m.nv))
        self.lo, self.hi = m.actuator_ctrlrange[:22].T
        self.axis = np.array([0.0, 0.0, 1.0])
        self.vert = {}
        for i in self.geoms:
            mesh = m.geom_dataid[i]
            a = m.mesh_vertadr[mesh]
            self.vert[i] = m.mesh_vert[a : a + m.mesh_vertnum[mesh]].astype(float)

    def fk(self, q: np.ndarray) -> None:
        d = self.d
        d.qpos[14:43] = q
        mj.mj_fwdPosition(self.m, d)

    def near(self, i: int) -> np.ndarray:
        """Project the origin onto the transverse convex hull of a finger mesh."""
        d = self.d
        v = self.vert[i] @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i] - self.axis
        p = v[np.argmin(np.sum(v[:, :2] ** 2, axis=1))]
        for _ in range(7):
            u = v[np.argmin(v[:, :2] @ p[:2])] - p
            a = np.clip(-(p[:2] @ u[:2]) / (u[:2] @ u[:2] + 1e-16), 0, 1)
            p = p + a * u
            if a < 1e-5:
                break
        return p

    def solve(self, ref: np.ndarray, pressure: float = 3.5):
        m, d = self.m, self.d
        x0 = np.r_[
            -78,
            -110,
            0,
            0,
            0,
            0,
            1.42,
            0.04,
            0.43,
            0.07,
            0.25,
            0.37,
            0,
            1.10,
            0.52,
            0.4,
            0,
            1.12,
            0.55,
            0.35,
            0,
            1.27,
            0.7,
            0.1,
            0.26,
            0,
            1.35,
            0.72,
        ]

        def pose(x):
            return np.r_[self.axis + x[:3] * 0.001, quat(Rot.from_rotvec(x[3:6]) * BASE), x[6:]]

        def fun(x):
            self.fk(pose(x))
            y = (d.xpos[KEYS] - self.axis) * 1000
            loss = [
                (x - x0) * np.r_[np.full(3, 0.15), np.full(3, 18), np.full(22, 4)],
                ((y - ref) * np.where((np.arange(21) % 4 == 0)[:, None], 0.75, 0.32)).ravel(),
            ]
            for i, z, side in zip(PAD, [10, 21, -1], [-1, 1, 1]):
                v = (self.vert[i] @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i] - self.axis) * 1000
                weight = np.exp(-(v[:, 1] * side - (v[:, 1] * side).min()) * 1.4)
                center = weight @ v / weight.sum()
                loss.append((center - [0, side * 8.0, z]) * [4, 5, 2])
                loss.append(np.array([np.linalg.norm(self.near(i)[:2]) * 1000 - 7.1]) * 12)
            # Keep the thumb clear of the other hand at two approach angles.
            for i in (55, 58, 60, 62):
                v = (self.vert[i] @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i] - self.axis) * 1000
                loss.append(
                    np.maximum(0, (v @ np.array([[1, 0.85], [0, -0.53], [0, 0]])).max(0) - [12, 22]) * 2
                )
            hits = []
            for i in self.geoms:
                if i in PAD[:3] or np.linalg.norm(d.geom_xpos[i, :2]) > 0.012 + m.geom_rbound[i]:
                    hits.append(0.0)
                else:
                    hits.append(min(0.0, np.linalg.norm(self.near(i)[:2]) * 1000 - 7.9))
            collision = np.zeros((34, 34))
            for c in d.contact:
                a, b = m.geom_bodyid[c.geom] - 3
                if 0 <= a < 34 and 0 <= b < 34:
                    collision[a, b] = min(collision[a, b], c.dist * 1000)
            loss.extend([np.array(hits) * 6, np.linalg.norm(collision, axis=0) * 4])
            return np.concatenate(loss)

        bounds = (np.r_[[-np.inf] * 6, self.lo], np.r_[[np.inf] * 6, self.hi])
        bounds[1][10] = 0.78
        result = least_squares(fun, x0, bounds=bounds, diff_step=1e-4, max_nfev=35)
        q = pose(result.x)
        self.fk(q)
        # Share the opposing thumb load between the two finger pads.
        tau = np.zeros(22)
        for i, force in zip(PAD, [pressure, -pressure * 0.5, -pressure * 0.5]):
            p = self.near(i)
            mj.mj_jac(m, d, self.jac, None, p + self.axis, m.geom_bodyid[i])
            tau += self.jac[:, 18:40].T @ np.array([0, force, 0])
        u = np.clip(q[7:] + tau / m.actuator_gainprm[:22, 0], self.lo, self.hi)
        return np.r_[q[:3] - self.axis, q[3:]], u, (d.xpos[KEYS] - self.axis).copy()
