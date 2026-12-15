from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

J = np.eye(3)[:, [1, 2, 0]]
IDS = [3, 5, 7, 8, 10, 12, 13, 14, 16, 18, 19, 20, 22, 24, 25, 26, 28, 31, 32, 33, 35]
ORDER = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def smooth(x, sigma):
    return gaussian_filter1d(x, sigma, axis=0, mode="nearest")


def quat(r):
    return r.as_quat()[..., [3, 0, 1, 2]]


def palm(h):
    x = unit(h[:, 17] - h[:, 5])
    z = unit(np.cross(x, h[:, 9] - h[:, 0]))
    return R.from_matrix(np.stack([x, np.cross(z, x), z], -1))


G = np.array(
    [
        0.90,
        -0.2,
        0.45,
        0.02,
        0.3,
        0.42,
        0.02,
        1.18,
        0.48,
        1.08,
        -0.15,
        1.25,
        0.64,
        1.0,
        -0.14,
        1.24,
        0.6,
        0.1,
        0.83,
        -0.045,
        1.19,
        0.56,
    ]
)
C = np.array([-6, 100, 76])
N = unit(np.array([-0.29, -0.775, 0.57]))
B = G.copy()
B[[0, 1, 5, 6, 7, 10, 19]] = [1.02, -0.17, 0.49, 0.00, 1.33, -0.22, 0.055]

AMPLITUDE = np.array(
    [
        0.09,
        0.1,
        0.15,
        0.13,
        0.15,
        0.12,
        0.10,
        0.155,
        0.12,
        0.1,
        0.09,
        0.18,
        0.15,
        0.09,
        0.07,
        0.13,
        0.12,
        0.045,
        0.12,
        0.1,
        0.17,
        0.13,
    ]
)


def cycle(
    params: np.ndarray, base: np.ndarray, limits: np.ndarray, steps: int = 90
) -> np.ndarray:
    phase = np.arange(steps) * (2 * np.pi / 90)
    harmonics = np.stack([np.full_like(phase, 0.68), np.cos(phase), np.sin(phase)], -1)
    return (base + harmonics @ (params.reshape(-1, 3, 22) * AMPLITUDE)).clip(*limits.T)


class Hand:
    def __init__(self, task):
        self.model = mj.MjModel.from_xml_path(str(task.scene_xml))
        self.data = mj.MjData(self.model)

    def points(self, f: np.ndarray) -> np.ndarray:
        a = self.data
        a.qpos[7:14] = [0, 0, 0, 1, 0, 0, 0]
        a.qpos[14:36] = f
        mj.mj_kinematics(self.model, a)
        return a.xpos[IDS] @ J


def pose(
    hand: Hand,
    h: np.ndarray,
    p: np.ndarray,
    o: R,
    f: np.ndarray,
    c: np.ndarray,
    n: np.ndarray,
) -> tuple[np.ndarray, R]:
    x = np.stack([hand.points(g) for g in f])
    w = palm(h)
    direction = o.apply([0, 1, 0])
    trans = p - w.apply(c)
    # Alternate weighted point alignment with a constraint on the ring normal.
    for _ in range(10):
        y = h - x @ w.as_matrix().transpose(0, 2, 1)
        e = np.linalg.norm(y - trans[:, None], axis=2)
        weights = np.ones_like(e)
        weights[:, 4::4] = 14
        weights /= np.maximum(e, 0.008)
        pos = p - w.apply(c)
        ep = np.linalg.norm(pos - trans, axis=1)
        wc = 180 + np.maximum(0, ep - 0.032) * 90000
        trans = ((weights[:, :, None] * y).sum(1) + wc[:, None] * pos) / (
            weights.sum(1) + wc
        )[:, None]
        a = w.apply(n)
        angle = np.linalg.norm(a - direction, axis=1)
        wn = 1 + np.maximum(0, angle - 0.21) * 90
        M = ((h - trans[:, None]) * weights[:, :, None]).transpose(0, 2, 1) @ x
        M += wc[:, None, None] * (p - trans)[:, :, None] * c[:, None]
        M += wn[:, None, None] * direction[:, :, None] * n[:, None]
        u, _, vt = np.linalg.svd(M)
        u[:, :, 2] *= np.linalg.det(u @ vt)[:, None]
        w = R.from_matrix(u @ vt)
    return trans, w


def interp(i, x):
    return np.stack([np.interp(np.arange(600), i, y) for y in np.array(x).T], axis=1)


def nominal(start, grip):
    c = (
        interp(
            [0, 85, 150, 345, 385, 599],
            [C, C, [-22, 96, 84], [-24, 95, 83], [-21, 92, 82], [-21, 92, 82]],
        )
        * 0.001
    )
    n = unit(
        interp(
            [0, 85, 145, 350, 395, 599],
            [
                N,
                N,
                [-0.59, -0.74, 0.34],
                [-0.61, -0.73, 0.34],
                [-0.69, -0.67, 0.28],
                [-0.69, -0.67, 0.28],
            ],
        )
    )
    shape = grip.copy()
    shape[[0, 5, 6, 7, 9, 10, 11, 14, 18, 19]] = [
        0.96,
        0.475,
        -0.015,
        1.25,
        1.24,
        -0.19,
        1.37,
        -0.24,
        0.58,
        0.2,
    ]
    drive = np.array(
        [
            1.04,
            -0.17,
            0.51,
            0.1,
            0.34,
            0.52,
            0.02,
            1.21,
            0.64,
            1.18,
            -0.15,
            1.15,
            0.72,
            0.94,
            -0.19,
            1.24,
            0.71,
            0.015,
            0.58,
            0.18,
            1.07,
            0.57,
        ]
    )
    end = drive.copy()
    end[9:17] = [0.70, -0.04, 1.05, 0.44, 0.89, -0.10, 1.11, 0.56]
    f = interp(
        [0, 13, 75, 104, 340, 390, 599], [start, shape, shape, drive, drive, end, end]
    )
    return f, c, n


def approach(start):
    f = interp([0, 13, 18, 44, 60, 80, 350, 387, 599], [start, G, B, B, G, G, G, G, G])
    c = (
        interp([0, 60, 90, 340, 385, 599], [C, C, [-7, 104, 80], [-7, 104, 80], C, C])
        * 0.001
    )
    n = unit(
        interp(
            [0, 60, 90, 340, 385, 599],
            [N, N, [-0.39, -0.75, 0.53], [-0.39, -0.75, 0.53], N, N],
        )
    )
    return f, c, n


class Plan:
    def __init__(self, task, parameters=None):
        self.hand = Hand(task)
        if parameters is None:
            with np.load(Path(__file__).with_name("grasp.npz")) as data:
                parameters = dict(data)
        self.start = parameters["start"].copy()
        self.start[7:16] = G[:9]
        self.prep = parameters["prep"]
        self.h = task.demo.hands["left"].joints_m[:, ORDER]
        self.p, q = task.demo.part_pose("ring")
        self.o = R.from_quat(q[:, [1, 2, 3, 0]])
        self.target = R.from_matrix(smooth(self.o.as_matrix(), 1.8))
        self.phase = {}
        self.adjust = {}
        self.wave = cycle(
            parameters["cycle"], self.prep[-1], self.hand.model.actuator_ctrlrange[:22]
        )[0]
        self.hold = self.wave[0].copy()
        self.hold[9:17] += (
            np.array([0.78, -0.08, 1.1, 0.53, 0.88, -0.13, 1.09, 0.57])
            - self.hold[9:17]
        ) * 0.75
        self.curl = np.array(
            [
                0.025,
                -0.065,
                0.08,
                -0.07,
                0.0,
                -0.16,
                -0.08,
                -0.13,
                0.0,
                -0.44,
                0.0,
                -0.26,
                -0.28,
                -0.03,
                0.10,
                -0.04,
                0.0,
                0.06,
                0.38,
                -0.265,
                0.29,
                0.0,
            ]
        )
        self.finish = np.array(
            [
                1.06,
                -0.155,
                0.49,
                0.05,
                0.38,
                0.43,
                -0.06,
                1.13,
                0.5,
                0.53,
                -0.085,
                0.91,
                0.34,
                0.75,
                -0.115,
                1.08,
                0.48,
                0.12,
                0.80,
                0.0,
                1.21,
                0.64,
            ]
        )
        self.close = parameters["close"]
        self.reference(*nominal(self.start[7:], self.prep[-1]))

    def reference(self, f, c, n):
        x, w = pose(self.hand, self.h, self.p, self.o, f, c, n)
        wrist = w * R.from_matrix(J.T)
        w0 = R.from_quat(self.start[[4, 5, 6, 3]])
        alpha = np.minimum(1, np.arange(600) / 9)
        x = self.start[:3] + alpha[:, None] * (x - self.start[:3])
        wrist = R.from_rotvec((wrist * w0.inv()).as_rotvec() * alpha[:, None]) * w0
        self.rot = R.from_matrix(smooth(wrist.as_matrix(), 2.2))
        self.pos = smooth(x, 2.2)
        self.vel = np.gradient(self.pos, axis=0) * 30
        self.omg = (self.rot[2:] * self.rot[:-2].inv()).as_rotvec() * 15
        self.omg = np.pad(self.omg, ((1, 1), (0, 0)), mode="edge")

    def feedforward(self, i):
        v = self.vel[i]
        x = (
            self.pos[i]
            + 0.207 * v
            + 0.0105 * (self.vel[i] - self.vel[i - 1]) * 30
            + [0, 0, 0.002]
        )
        w = (
            R.from_rotvec(
                0.204 * self.omg[i] + 0.010 * (self.omg[i] - self.omg[i - 1]) * 30
            )
            * self.rot[i]
        )
        return x, w

    def fingers(self, key, tick, i, rel):
        if i < 83:
            grasp = self.prep[np.searchsorted([45, 105], tick, side="right")]
            amount = 0.90 * np.interp(i, [0, 45, 55, 65, 80], [0, 0, 1, 1, 0])
            return (grasp + amount * self.curl).clip(
                *self.hand.model.actuator_ctrlrange[:22].T
            )
        phase = self.phase.get(key, 0.0)
        if i >= 358:
            u = self.wave[int(phase) % 90]
            return u + (self.close - u) * np.clip((i - 358) / 9, 0, 1)
        blend = 0.5 * np.clip((i - 351) / 20, 0, 1)
        settle = (self.finish - self.hold) * blend
        spin = (rel.inv() * self.rot[i].inv() * self.target[min(i + 3, 599)]).as_rotvec(
            degrees=True
        )[1]
        speed = np.clip(spin * 0.068, -0.75, 1.1) if i <= 351 else 0.0
        self.phase[key] = phase + speed * 3
        u = self.wave[int(phase) % 90]
        return u + (self.hold - u) * np.clip((i - 351) / 10, 0, 1) + settle

    def control(self, frame: dict) -> np.ndarray:
        i = min(round(frame["tick"] / 10) + 1, 599)
        x, w = self.feedforward(i)
        key = frame["episode_id"]
        r = frame["bodies"]["object_ring"]
        current = R.from_quat([r[4], r[5], r[6], r[3]])
        q = frame["robot_q"]
        joint = R.from_quat([q[4], q[5], q[6], q[3]])
        # Estimate the grasp transform from the delayed wrist and object measurements.
        rel = joint.inv() * current
        u = self.fingers(key, frame["tick"], i, rel)
        delta = self.target[i] * (self.rot[i] * rel).inv()
        corr, drift = self.adjust.get(key, (np.zeros(3), np.zeros(3)))
        move = delta.as_rotvec()
        strength = np.clip(0.91 - 0.24 / (np.linalg.norm(move) + 0.001), 0.13, 0.70)
        move *= min(strength, 0.52 / (np.linalg.norm(move) + 0.001))
        corr = 0.89 * corr + 0.11 * move
        cmd = R.from_rotvec(corr) * self.rot[i]
        tip = self.hand.points(q[7:29])[4::4].mean(0) @ J.T
        target = self.h[i, 4::4].mean(0) - cmd.apply(tip)
        center = joint.inv().apply(np.array(r[:3]) - q[:3])
        pos = self.p[i] - cmd.apply(center)
        diff = pos - target
        target += diff * max(0.10, 1 - 0.033 / (np.linalg.norm(diff) + 1e-6))
        drift = 0.84 * drift + 0.16 * (target - self.pos[i])
        self.adjust[key] = (corr, drift)
        x = x + drift + 0.51 * (target - self.pos[i] - drift)
        w = R.from_rotvec(corr + 0.47 * (move - corr)) * w
        return np.r_[x, quat(w), u]
