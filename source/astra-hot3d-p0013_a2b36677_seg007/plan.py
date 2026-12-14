"""Bimanual contact schedules and MuJoCo differential IK."""

from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

ORDER = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
TIPS = np.arange(4, 21, 4)
SIDES = ("left", "right")


def quat(r):
    return r.as_quat(scalar_first=True)


def rot(q):
    return R.from_quat(q, scalar_first=True)


def align(a, b):
    u, _, v = np.linalg.svd(a.T @ b)
    return R.from_matrix(v.T @ np.diag([1, 1, np.linalg.det(u @ v)]) @ u.T)


def ids(m, side):
    groups = ["hand_C_MC", "thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"]
    for finger in ("index", "middle", "ring", "pinky"):
        groups.extend(f"{finger}_{j}" for j in ("PP", "MP", "DP", "fingertip"))
    return np.array([m.body(f"{side}_{g}").id for g in groups])


class Plan:
    def __init__(self, task: Path):
        t = h2r_io.load_task(task)
        m = self.m = mj.MjModel.from_xml_path(str(t.scene_xml))
        self.d = mj.MjData(m)
        self.h = np.stack([t.demo.hands[s].joints_m[:, ORDER] for s in SIDES], axis=1)
        self.ids = np.stack([ids(m, s) for s in SIDES])
        self.com = m.body_ipos[1].copy()
        p, q = t.demo.part_pose("target")
        self.r = rot(q)
        self.c = p + self.r.apply(self.com)
        self.local = (self.h - self.c[:, None, None]) @ self.r.as_matrix()[:, None]
        self.bounds = m.jnt_range[2:24].T
        self.weights = np.ones((21, 1))
        self.weights[TIPS] = 2.2
        self.weights[1:4] = 0.7

    def pose(self, side, ref):
        m, d = self.m, self.d
        q = d.qpos[7:].reshape(2, 29)[side]
        q[:] = 0
        q[3] = 1.0
        q[7:] = [1.1, 0, 0.3, 0, 0.35] + [0.32, 0, 0.45, 0.3] * 3 + [0.1, 0.35, 0, 0.45, 0.3]
        mj.mj_kinematics(m, d)
        x = d.xpos[self.ids[side]]
        points = [5, 9, 13, 17]
        r = align(x[points] - x[0], ref[points] - ref[0])
        q[:3] = ref[0]
        q[3:7] = quat(r)
        return q.copy()

    def fit(self, side, ref, start=None, steps=25, pinch=None):
        m, d = self.m, self.d
        q = d.qpos[7:].reshape(2, 29)[side]
        q[:] = self.pose(side, ref) if start is None else start
        bodies = self.ids[side]
        jac = np.empty((21, 3, m.nv))
        reg = np.diag([0.08] * 3 + [0.008] * 3 + [0.005] * 22)
        dofs = slice(6 + 28 * side, 34 + 28 * side)
        vel = np.zeros(m.nv)
        for i in range(steps):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            for j, b in enumerate(bodies):
                mj.mj_jacBody(m, d, jac[j], None, b)
            A = (jac[:, :, dofs] * self.weights[:, :, None]).reshape(63, 28)
            y = ((ref - d.xpos[bodies]) * self.weights).ravel()
            H = A.T @ A + reg**2
            rhs = A.T @ y
            if pinch is not None:
                self.constrain(side, pinch, H, rhs, dofs)
            delta = np.linalg.solve(H, rhs)
            for _ in range(3):
                lim = np.clip(q[7:] + delta[6:], *self.bounds) - q[7:]
                fixed = np.where(abs(lim - delta[6:]) > 1e-8)[0] + 6
                H[fixed, fixed] += 1
                rhs[fixed] += lim[fixed - 6]
                delta = np.linalg.solve(H, rhs)
            vel[dofs] = delta / max(1, np.max(abs(delta[3:])) / 0.25)
            mj.mj_integratePos(m, d.qpos, vel, 1.0)
            q[7:] = np.clip(q[7:], *self.bounds)
        return q.copy()

    def constrain(self, side, pinch, H, rhs, dofs):
        m, d = self.m, self.d
        axis, sign, forces = pinch
        jac = np.empty((3, m.nv))
        mj.mj_fwdPosition(m, d)
        for c in d.contact:
            a, b = m.geom_bodyid[c.geom]
            if min(a, b) == 0 or max(a, b) < 2 or max(a, b) // 36 != side:
                continue
            mj.mj_jac(m, d, jac, None, c.pos, b)
            j = c.frame[:3] @ jac[:, dofs]
            if a > 1:
                mj.mj_jac(m, d, jac, None, c.pos, a)
                j -= c.frame[:3] @ jac[:, dofs]
            H += 30 * np.outer(j, j)
            rhs += 30 * (-c.dist + 0.0001) * j
        for i, f in enumerate(forces):
            if not f:
                continue
            body = self.ids[side, TIPS[i] - 1]
            n = sign if i == 0 else -sign
            verts = self.pads[side, i] @ d.xmat[body].reshape(3, 3).T + d.xpos[body]
            point = verts[np.argmin(verts[:, axis] * n)]
            mj.mj_jac(m, d, jac, None, point, body)
            j = jac[axis, dofs]
            H += 50 * np.outer(j, j)
            rhs += 50 * (0.0368 * n - point[axis]) * j

    def prepare(self):
        m, d = self.m, self.d
        self.pads = {}
        for s in range(2):
            for i in range(5):
                body = self.ids[s, TIPS[i] - 1]
                points = []
                for g in np.where((m.geom_bodyid == body) & (m.geom_contype > 0))[0]:
                    k = m.geom_dataid[g]
                    v = m.mesh_vert[m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]]
                    points.append(rot(m.geom_quat[g]).apply(v) + m.geom_pos[g])
                self.pads[s, i] = np.vstack(points)
        d.qpos[:7] = np.r_[-self.com, 1.0, 0.0, 0.0, 0.0]
        self.grips = []
        for s, k, a, b, axis, sign, f, goals in GRIPS:
            d.qpos[7:].reshape(2, 29)[:, 0] = 2
            ref = self.local[k, s].copy()
            ref[TIPS] = np.array(goals) * 0.001
            q = self.fit(s, ref)
            q = self.fit(s, ref, q, 45, (axis, sign, f))
            mj.mj_forward(m, d)
            J = np.empty((3, m.nv))
            tau = np.zeros(22)
            for i, w in enumerate(f):
                body = self.ids[s, TIPS[i] - 1]
                point = d.xpos[body] + d.xmat[body].reshape(3, 3) @ np.array([0.021, 0, 0])
                mj.mj_jac(m, d, J, None, point, body)
                tau += J[axis, 12 + 28 * s : 34 + 28 * s] * (-sign * w)
            self.grips.append((s, a, b, q, tau))

    def regrasp(self, q, load):
        m, d = self.m, self.d
        jac = np.empty((3, m.nv))
        J = np.empty((21, 3, m.nv))
        v = np.zeros(m.nv)
        # Couple both hands near exchanges, keeping loaded tips anchored.
        for k in [*range(63, 92), *range(116, 164)]:
            both = d.qpos[7:].reshape(2, 29)
            both[:] = q[k]
            original = both.copy()
            mj.mj_kinematics(m, d)
            anchor = d.xpos[self.ids]
            for j in range(18):
                mj.mj_fwdPosition(m, d)
                H = np.zeros((56, 56))
                rhs = np.zeros(56)
                mj.mj_differentiatePos(m, v, 1.0, d.qpos, np.r_[d.qpos[:7], original.ravel()])
                for s in range(2):
                    sl = slice(28 * s, 28 * (s + 1))
                    for i, b in enumerate(self.ids[s]):
                        mj.mj_jacBody(m, d, J[i], None, b)
                    A = J[:, :, 6:][:, :, sl].reshape(63, 28)
                    w = np.ones(21)
                    w[TIPS] = 3
                    g = load[k, s]
                    B = A.T * np.repeat(w * w, 3)
                    reg = np.array([0.45] * 3 + [0.023] * 3 + [0.014] * 22) ** 2
                    target = self.local[k, s] * (1 - g) + g * anchor[s]
                    H[sl, sl] = B @ A + np.diag(reg)
                    rhs[sl] = B @ (target - d.xpos[self.ids[s]]).ravel() + reg * v[6:][sl]
                    C = A.reshape(21, 3, -1)[TIPS].reshape(-1, 28)
                    H[sl, sl] += g * 200 * C.T @ C
                    rhs[sl] += g * 200 * C.T @ (anchor[s, TIPS] - d.xpos[self.ids[s, TIPS]]).ravel()
                for ct in d.contact:
                    a, b = m.geom_bodyid[ct.geom]
                    if min(a, b) == 0:
                        continue
                    mj.mj_jac(m, d, jac, None, ct.pos, b)
                    row = ct.frame[:3] @ jac[:, 6:]
                    mj.mj_jac(m, d, jac, None, ct.pos, a)
                    row -= ct.frame[:3] @ jac[:, 6:]
                    gap = 0.004 if a > 1 and a // 36 != b // 36 else 0.0005
                    H += 70 * np.outer(row, row)
                    rhs += 70 * (gap - ct.dist) * row
                for _ in range(4):
                    delta = np.linalg.solve(H, rhs)
                    for s in range(2):
                        f = delta[28 * s + 6 : 28 * s + 28]
                        y = both[s, 7:]
                        diff = np.clip(y + f, *self.bounds) - y
                        ix = np.where(abs(diff - f) > 0.0001)[0]
                        H[28 * s + 6 + ix, 28 * s + 6 + ix] += 5
                        rhs[28 * s + 6 + ix] += 5 * diff[ix]
                v[6:] = delta * 0.6 / max(1, abs(delta).max() / 0.3)
                mj.mj_integratePos(m, d.qpos, v, 1.0)
                both[:, 7:] = np.clip(both[:, 7:], *self.bounds)
            q[k] = both

    def solve(self):
        self.prepare()
        n = len(self.h)
        q = np.empty((n, 2, 29))
        load = np.zeros((n, 2))
        squeeze = np.zeros((n, 2, 22))
        t = np.arange(n)
        for i in range(n):
            for s in range(2):
                q[i, s] = self.fit(s, self.local[i, s], steps=16)
        for s, a, b, g, tau in self.grips:
            w = np.clip(np.minimum(t - a + 5, b + 5 - t) / 5, 0, 1)
            w = w * w * (3 - 2 * w)
            v = np.clip(np.minimum(t - a + 1, b + 1 - t) / 3, 0, 1)
            load[:, s] += v
            squeeze[:, s] += v[:, None] * tau
            q[:, s, 3:7] *= np.where(q[:, s, 3:7] @ g[3:7] < 0, -1.0, 1.0)[:, None]
            q[:, s] += w[:, None] * (g - q[:, s])
        self.regrasp(q, load)
        for s in range(2):
            q[:, s, :3] = self.r.apply(q[:, s, :3]) + self.c
            q[:, s, 3:7] = (self.r * rot(q[:, s, 3:7])).as_quat(scalar_first=True)
            q[1:, s, 3:7] *= np.cumprod(np.where((q[1:, s, 3:7] * q[:-1, s, 3:7]).sum(1) < 0, -1.0, 1.0))[
                :, None
            ]
        q = gaussian_filter1d(q, 1.25, axis=0, mode="nearest")
        q[:, :, 3:7] /= np.linalg.norm(q[:, :, 3:7], axis=-1, keepdims=True)
        q[:10, 1, 2] -= np.linspace(0.004, 0, 10)
        return self.inverse(q, load, squeeze)

    def inverse(self, q, load, squeeze):
        m, d = self.m, self.d
        n = len(q)
        t = np.arange(n)
        time = np.arange(10 * (n - 1) + 1) / 10
        x = CubicSpline(t, q, bc_type="clamped")(time)
        x[:, :, 3:7] /= np.linalg.norm(x[:, :, 3:7], axis=-1, keepdims=True)
        w = CubicSpline(t, load / np.maximum(load.sum(1, keepdims=True), 1))(time)
        grip = CubicSpline(t, squeeze)(time)
        c = CubicSpline(t, gaussian_filter1d(self.c, 1.3, axis=0))(time)
        # Wrist angular velocity is expressed in the free joint's body frame.
        vel = np.gradient(x, axis=0) * 300
        vel = np.delete(vel, 6, axis=-1)
        for s in range(2):
            r = rot(x[:, s, 3:7])
            vel[1:, s, 3:6] = (r[:-1].inv() * r[1:]).as_rotvec() * 300
        vel[0] = 0
        acc = np.gradient(vel, axis=0) * 300
        force = (np.gradient(np.gradient(c, axis=0), axis=0) * 90000 + [0, 0, 9.81]) * 0.5
        effort = np.zeros(m.nv)
        u = x.copy()
        kp = m.actuator_gainprm[:, 0].reshape(2, 22)
        kd = -m.actuator_biasprm[:, 2].reshape(2, 22)
        for i, y in enumerate(x):
            d.qpos[7:] = y.ravel()
            d.qvel[6:] = vel[i].ravel()
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            mj.mj_comVel(m, d)
            d.qacc[6:] = acc[i].ravel()
            mj.mj_rne(m, d, 1, effort)
            mj.mj_passive(m, d)
            tau = (effort - d.qfrc_passive)[6:].reshape(2, 28)
            r = rot(y[:, 3:7])
            F = force[i] * w[i, :, None]
            u[i, :, :3] += (tau[:, :3] + 62.42 * vel[i, :, :3] + F) / 300
            torque = tau[:, 3:6] + 4.06 * vel[i, :, 3:6] + r.inv().apply(np.cross(c[i] - y[:, :3], F))
            u[i, :, 3:7] = quat(r * R.from_rotvec(torque / 20))
            u[i, :, 7:] += (tau[:, 6:] + grip[i] + kd * vel[i, :, 6:]) / kp
        return x, u


# Side, reference frame, hold interval, face axis and sign, pad forces (N), tip goals (mm).
GRIPS = [
    (
        1,
        12,
        -4,
        29,
        2,
        1,
        [17, 0, 0, -8, -9],
        [[5, -32, 44], [46, 42, 23], [48, 48, -25], [7, -3, -43], [0, -56, -43]],
    ),
    (
        0,
        50,
        30,
        73,
        2,
        1,
        [17, -7, -6, -4, 0],
        [[-10, -15, 44], [-21, 13, -44], [-12, -17, -44], [-12, -45, -44], [-21, -77, -48]],
    ),
    (
        1,
        93,
        75,
        127,
        0,
        -1,
        [20, -6, -9, -5, 0],
        [[-44, -10, -1], [44, 24, 5], [44, -9, -3], [44, -40, -2], [52, -69, 15]],
    ),
    (
        0,
        139,
        127,
        153,
        0,
        1,
        [18, -8, -8, -2, 0],
        [[44, 43, 7], [-44, 58, 2], [-44, 28, 0], [-48, 3, -6], [-47, -21, -6]],
    ),
    (
        1,
        162,
        153,
        180,
        0,
        1,
        [18, 0, -8, -7, -3],
        [[44, 13, -12], [-45, 64, -7], [-44, 35, -11], [-44, 8, -11], [-44, -22, -12]],
    ),
]
