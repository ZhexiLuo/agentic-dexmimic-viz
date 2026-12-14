"""Kinematic retargeting and handle-relative pinch planning."""

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

ORDER = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
TIPS = np.arange(4, 21, 4)
HANDLE = Rotation.from_euler("y", -0.496)
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def keypoints(model, side):
    names = [side + "_hand_C_MC"]
    for finger in FINGERS:
        segments = ("MC", "PP", "DP") if finger == "thumb" else ("PP", "MP", "DP")
        names.extend(f"{side}_{finger}_{s}" for s in (*segments, "fingertip"))
    return np.array([model.body(name).id for name in names])


def rotation(q):
    return Rotation.from_quat(q, scalar_first=True)


def quat(r):
    return r.as_quat(scalar_first=True)


def transform(pose, p, r):
    return np.concatenate(
        (p + r.apply(pose[..., :3]), quat(r * rotation(pose[..., 3:7])), pose[..., 7:]),
        axis=-1,
    )


def blend(a, b, u):
    v = (1 - u) * a + u * b
    v[3:7] = quat(
        rotation(a[3:7])
        * Rotation.from_rotvec(
            u * (rotation(a[3:7]).inv() * rotation(b[3:7])).as_rotvec()
        )
    )
    return v


class Hand:
    def __init__(self, model, side):
        self.m = model
        self.d = mj.MjData(model)
        self.side = side
        self.ids = keypoints(model, side)
        self.q0 = model.joint(side + "_wrist_joint").qposadr[0]
        self.v0 = model.joint(side + "_wrist_joint").dofadr[0]
        self.sl = slice(self.q0, self.q0 + 29)
        self.vs = slice(self.v0, self.v0 + 28)
        self.limits = model.jnt_range[model.joint(side + "_wrist_joint").id + 1 :][
            :22
        ].T
        self.d.qpos[7:10] = [0, 0, -2]
        self.d.qpos[36:39] = [0, 0, -4]
        self.d.qpos[:7] = [0, 0, 0, *quat(HANDLE.inv())]
        self.J = np.zeros((21, 3, model.nv))
        self.dq = np.zeros(model.nv)

    def fk(self, x):
        self.d.qpos[self.sl] = x
        mj.mj_kinematics(self.m, self.d)
        mj.mj_comPos(self.m, self.d)
        return self.d.xpos[self.ids]

    def init(self, target):
        x = np.array(
            [
                0.0,
                0,
                0,
                1,
                0,
                0,
                0,
                1.15,
                0,
                0.45,
                0,
                0.35,
                *([0.5, 0, 0.8, 0.4] * 3),
                0.15,
                0.5,
                0,
                0.8,
                0.4,
            ]
        )
        indices = [0, 1, 5, 9, 13, 17]
        base = self.fk(x)[indices]
        r, _ = Rotation.align_vectors(target[indices] - target[0], base)
        x[:3] = target[0]
        x[3:7] = quat(r)
        return x

    def solve(self, target, start=None, steps=25, tips=2.3, anchors=None, weight=0.0):
        x = self.init(target) if start is None else start.copy()
        weights = np.ones((21, 3))
        weights[TIPS] = tips
        bias = x.copy()
        reg = np.array([0.3] * 3 + [0.02] * 3 + [0.005] * 22)
        for _ in range(steps):
            points = self.fk(x)
            for j, body, pos in zip(self.J, self.ids, points):
                mj.mj_jac(self.m, self.d, j, None, pos, body)
            A = (self.J[:, :, self.vs] * weights[:, :, None]).reshape(-1, 28)
            b = ((target - points) * weights).ravel()
            lhs = A.T @ A
            rhs = A.T @ b
            if anchors is not None:
                ids, pos, gain = anchors
                J = (self.J[ids, :, self.vs] * gain[:, None, None]).reshape(-1, 28)
                lhs += J.T @ J
                rhs += J.T @ ((pos - points[ids]) * gain[:, None]).ravel()
            diff = np.r_[
                bias[:3] - x[:3],
                (rotation(x[3:7]).inv() * rotation(bias[3:7])).as_rotvec(),
                bias[7:] - x[7:],
            ]
            lhs.flat[::29] += reg**2 * (3 + weight)
            rhs += reg**2 * (weight + 0.4) * diff
            move = np.linalg.solve(lhs, rhs)
            for _ in range(5):
                active = ((x[7:] <= self.limits[0] + 1e-7) & (move[6:] < 0)) | (
                    (x[7:] >= self.limits[1] - 1e-7) & (move[6:] > 0)
                )
                if not active.any():
                    break
                ids = np.where(active)[0] + 6
                lhs[ids, :] = 0
                lhs[ids, ids] = 1
                rhs[ids] = 0
                move = np.linalg.solve(lhs, rhs)
            self.dq[self.vs] = move
            mj.mj_integratePos(
                self.m,
                self.d.qpos,
                self.dq,
                min(0.8, 0.28 / max(0.01, abs(move[3:]).max())),
            )
            x = self.d.qpos[self.sl].copy()
            x[7:] = np.clip(x[7:], *self.limits)
        return x


def grip(hand, ref, phase):
    if phase == "pickup":
        tips = [
            [143, 12, 25],
            [111, 12, -6],
            [149, 10, -7],
            [179, 9, -22],
            [203, 12, -12],
        ]
    elif phase == "carry":
        tips = [
            [139, 10, 25],
            [114, 21, -5],
            [145, 7, -7],
            [147, -14, -16],
            [153, -37, -10],
        ]
    elif phase == "hold":
        tips = [[49, 30, 10], [19, 7, 2], [46, 5, -4], [71, 5, -5], [92, 3, -5]]
    else:
        tips = [[111, 23, 16], [88, 3, -2], [110, 0, -1], [131, -3, -2], [152, -3, -3]]
    pos = np.array(tips) * 0.001
    return hand.solve(
        ref, steps=45, tips=1.0, anchors=(TIPS, pos, np.array([8, 7, 7, 4, 3]))
    )


def reference(task, side):
    p, q = task.demo.part_pose("target")
    r = rotation(q) * HANDLE
    world = task.demo.hands[side].joints_m[:, ORDER].astype(float)
    local = np.einsum("tji,tkj->tki", r.as_matrix(), world - p[:, None])
    return p, r, world, local


def path(task, hand):
    p, r, world, local = reference(task, hand.side)
    if hand.side == "right":
        keys = [(4, "pickup"), (33, "carry"), (384, "return")]
        blend_keys = [(0, 1), (57, 1), (61, 0), (352, 0), (358, 1), (400, 1), (407, 0)]
    else:
        keys = [(56, "hold"), (110, "hold"), (220, "hold"), (360, "hold")]
        blend_keys = [(48, 0), (52, 1), (369, 1), (375, 0)]
    grips = [grip(hand, local[i], phase) for i, phase in keys]
    out = []
    x = None
    for i, target in enumerate(world):
        amount = np.interp(i, *zip(*blend_keys))
        if amount < 1:
            x = hand.solve(target, x, steps=30 if x is None else 6, weight=3)
        else:
            x = None
        if amount > 0:
            k = np.interp(i, [i0 for i0, _ in keys], np.arange(len(keys)))
            if hand.side == "right":
                k = np.interp(i, [6, 26, 80, 350], [0, 1, 1, 2])
            g = blend(grips[int(k)], grips[int(np.ceil(k))], k % 1)
            y = transform(g, p[i], r[i])
            out.append(y if x is None else blend(x, y, amount))
        else:
            out.append(x)
    return np.array(out)


def smooth(x):
    for i in range(1, len(x)):
        if x[i, 3:7] @ x[i - 1, 3:7] < 0:
            x[i, 3:7] *= -1
    y = gaussian_filter1d(x, 1.2, axis=0, mode="nearest")
    y[:, 3:7] = quat(rotation(y[:, 3:7]))
    return y


def build(task):
    m = mj.MjModel.from_xml_path(str(task.scene_xml))
    return np.stack([smooth(path(task, Hand(m, s))) for s in task.hand_sides], axis=1)
