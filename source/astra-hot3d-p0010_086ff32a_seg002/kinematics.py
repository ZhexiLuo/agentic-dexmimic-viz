import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
TIPS = np.arange(4, 21, 4)
FINGERS = ["thumb", "index", "middle", "ring", "pinky"]


def rotation(q):
    return Rotation.from_quat(q, scalar_first=True)


def quat(r):
    return r.as_quat(scalar_first=True)


def transform(q, p, r):
    out = q.copy()
    out[..., :3] = p + r.apply(q[..., :3])
    out[..., 3:7] = quat(r * rotation(q[..., 3:7]))
    return out


class Hand:
    def __init__(self, task, model, side):
        self.model = model
        self.data = mj.MjData(model)
        self.side = side
        names = ["hand_C_MC"]
        for finger in FINGERS:
            for link in (
                ["MC", "PP", "DP"] if finger == "thumb" else ["PP", "MP", "DP"]
            ) + ["fingertip"]:
                names.append(f"{finger}_{link}")
        self.ids = np.array([model.body(f"{side}_{n}").id for n in names])
        j = model.joint(side + "_wrist_joint")
        self.i = j.qposadr[0]
        self.v = j.dofadr[0]
        self.limits = model.jnt_range[j.id + 1 : j.id + 23].T
        self.human = task.demo.hands[side].joints_m[:, MANO]
        self.p, q = task.demo.part_pose("target")
        self.r = rotation(q)
        self.local = (self.human - self.p[:, None]) @ self.r.as_matrix()
        self.neutral = np.array(
            [1.25, 0, 0.35, 0, 0.4] + [0.4, 0, 0.65, 0.4] * 3 + [0.1, 0.4, 0, 0.65, 0.4]
        )
        self.jac = np.empty((3, model.nv))

    def fk(self, q):
        a, m = self.data, self.model
        a.qpos[self.i : self.i + 29] = q
        mj.mj_kinematics(m, a)
        mj.mj_comPos(m, a)
        return a.xpos[self.ids]

    def jacobian(self, point, body):
        mj.mj_jac(self.model, self.data, self.jac, None, point, body)
        return self.jac[:, self.v : self.v + 28].copy()

    def align(self, target):
        q = np.r_[0, 0, 0, 1, 0, 0, 0, self.neutral]
        src = self.fk(q)
        palm = [0, 5, 9, 13, 17]
        r, _ = Rotation.align_vectors(target[palm] - target[0], src[palm])
        return transform(q, target[0], r)

    def fit(self, target, prev=None, pads=None, iterations=16):
        q = self.align(target) if prev is None else prev.copy()
        weights = np.ones(21)
        weights[TIPS] = 2.5
        reg = np.full(22, 0.021 if pads is not None else 0.009)
        if prev is not None:
            reg[:] = 0.013
        for _ in range(iterations):
            pos = self.fk(q)
            jac = np.array([self.jacobian(x, b) for x, b in zip(pos, self.ids)])
            a = (jac * weights[:, None, None]).reshape(-1, 28)
            b = ((target - pos) * weights[:, None]).ravel()
            if pads is not None:
                k = TIPS[: len(pads)]
                center = pos[k] * 0.68 + pos[k - 1] * 0.32
                jpad = jac[k] * 0.68 + jac[k - 1] * 0.32
                a = np.vstack((a, 12 * jpad.reshape(-1, 28)))
                b = np.r_[b, 12 * (pads - center).ravel()]
            h = a.T @ a
            g = a.T @ b
            h.flat[::29] += np.r_[
                np.full(3, 0.1), np.full(3, 0.00025), reg**2 + 0.00015
            ]
            g[6:] += reg**2 * ((self.neutral if prev is None else prev[7:]) - q[7:])
            delta = np.linalg.solve(h, g)
            for _ in range(3):
                hit = (
                    np.where(
                        (q[7:] + delta[6:] < self.limits[0])
                        | (q[7:] + delta[6:] > self.limits[1])
                    )[0]
                    + 6
                )
                if len(hit) == 0:
                    break
                h[hit] = np.eye(28)[hit]
                g[hit] = np.clip(q[7:] + delta[6:], *self.limits)[hit - 6] - q[hit + 1]
                delta = np.linalg.solve(h, g)
            delta *= min(0.65, 0.23 / np.max(abs(delta)))
            q[:3] += delta[:3]
            q[3:7] = quat(rotation(q[3:7]) * Rotation.from_rotvec(delta[3:6]))
            q[7:] = np.clip(q[7:] + delta[6:], *self.limits)
        return q
