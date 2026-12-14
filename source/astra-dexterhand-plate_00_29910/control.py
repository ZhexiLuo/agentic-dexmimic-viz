"""Plate motion and wrist servo feedforward."""

from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from grasp import BASE, FINGERS, NORMAL, Hand
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Rot

ORDER = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
TIPS = np.arange(4, 21, 4)


def smooth(x: np.ndarray, width: float) -> np.ndarray:
    return gaussian_filter1d(x, width, axis=0, mode="nearest")


def rotation(q: np.ndarray) -> Rot:
    return Rot.from_quat(q, scalar_first=True)


class Plan:
    def __init__(self, path: Path):
        demo = h2r_io.load_task(path).demo
        self.h = demo.hands["left"].joints_m[:, ORDER]
        p, q = demo.part_pose("plate")
        self.p, self.o = p, rotation(q)
        hand = Hand(path)
        self.x = np.load(Path(__file__).with_name("grasp.npy"))
        hand.update(self.x)
        self.base = Rot.from_rotvec(self.x[3:6]) * BASE
        names = ["left_wrist_carriage"]
        for finger in FINGERS:
            links = ["MC", "PP", "DP"] if finger == "thumb" else ["PP", "MP", "DP"]
            names.extend(f"left_{finger}_{link}" for link in [*links, "fingertip"])
        self.keys = hand.d.xpos[[hand.m.body(n).id for n in names]] - [0, 0, 1]
        self.points = hand.contacts()
        self.jac = []
        for (b, _), point in zip(hand.clouds, self.points):
            jac = np.empty((3, hand.m.nv))
            mj.mj_jac(hand.m, hand.d, jac, None, point + [0, 0, 1], b)
            self.jac.append(jac[:, 12:34].copy())
        self.jac = np.array(self.jac)
        self.k = hand.m.actuator_gainprm[:22, 0].copy()
        force = np.array([-6, 1.85, 1.65, 1.35, 1.15])
        self.fingers = self.x[6:] + force @ self.jac[:, 1] / self.k
        self.trajectory()
        self.stroke()

    def trajectory(self) -> None:
        t = np.arange(len(self.p))
        weights = np.ones(21)
        weights[TIPS] = 2
        weights /= weights.sum()
        c = weights @ self.keys
        target = self.h.transpose(0, 2, 1) @ weights
        covariance = (self.h - target[:, None]).transpose(0, 2, 1) @ (
            (self.keys - c) * weights[:, None]
        )
        u, _, v = np.linalg.svd(covariance)
        ideal = Rot.from_matrix(u @ v)
        delta = (ideal.inv() * self.o).as_quat()
        twist = 2 * np.arctan2(delta[:, 1], delta[:, 3])
        aligned = self.o * Rot.from_rotvec(-twist[:, None] * NORMAL)
        tilt = (aligned.inv() * ideal).as_rotvec()
        # During fast spin, leave more tilt margin for the alternating supports.
        cap = np.interp(t, [120, 140], [3, 11])
        tilt *= np.minimum(1, np.deg2rad(cap) / np.linalg.norm(tilt, axis=1))[:, None]
        angles = np.interp(
            t,
            [0, 12, 58, 76, 106, 120, 140, 183, 244, 394, 599],
            [0, 2, 72, 91, 158, 173, 209, 209, 242, 370, 370],
        )
        # Split the observed rotation into wrist motion and in-hand spin.
        self.spin = smooth(np.deg2rad(angles), 4)
        r = (
            self.o
            * Rot.from_rotvec(-self.spin[:, None] * NORMAL)
            * Rot.from_rotvec(tilt)
        )
        self.r = Rot.from_matrix(smooth(r.as_matrix(), 2.4))
        self.w = self.r * self.base
        center = smooth(target, 2.4) - self.r.apply(c)
        diff = self.p - center
        center += diff * np.minimum(
            0.32, 0.008 / (np.linalg.norm(diff, axis=1)[:, None] - 0.020).clip(0.001)
        )
        self.pos = center + self.r.apply(self.x[:3])
        self.feedforward()

    def stroke(self) -> None:
        t = np.arange(len(self.p) * 2) / 2
        # Index and pinky sweep together, alternating with middle and ring.
        phase = 2 * np.pi * 1.45 * t[:, None] / 30 + np.pi * np.array([0, 0, 1, 1, 0])
        contact = np.cos(phase)
        lift = np.minimum(0, contact) * 0.008
        lift[:, 0] = 0
        tangent = np.cross(NORMAL, self.points + [0.006, 0, 0.003])
        tangent[0] = 0
        inverse = np.linalg.pinv(self.jac)
        swing = np.sin(phase)[:, :, None] * tangent
        normal = np.maximum(0, contact) + 0.2
        normal[:, 0] = 0
        normal *= 5 / normal.sum(1)[:, None]
        normal[:, 0] = -5
        baseline = lift @ inverse[:, :, 1] + normal @ self.jac[:, 1] / self.k
        drive = np.einsum("ijn,tin->tj", inverse, swing)
        self.rest = self.x[6:] + baseline + 0.3 * np.gradient(baseline, axis=0)
        self.drive = drive + 0.3 * np.gradient(drive, axis=0)
        self.amplitude = np.interp(
            t,
            [0, 8, 130, 142, 175, 207, 373, 394],
            [0, 0.34, 0.34, 0, 0, 0.215, 0.215, 0],
        )
        self.active = np.interp(
            t, [0, 5, 133, 143, 175, 200, 385, 397], [0, 1, 1, 0, 0, 1, 1, 0]
        )

    def feedforward(self) -> None:
        v = np.gradient(self.pos, axis=0) * 30
        a = np.gradient(v, axis=0) * 30
        w = (self.w[:-1].inv() * self.w[1:]).as_rotvec() * 30
        w = np.vstack([w, w[-1]])
        dw = np.gradient(w, axis=0) * 30
        # Invert the nominal damped wrist servo, including the weight of the plate.
        self.u = self.pos + (62.43 * v + 3.25 * a + [0, 0, 0.49]) / 300
        self.uw = self.w * Rot.from_rotvec((4.07 * w + 0.206 * dw) / 20)

    def start(self) -> np.ndarray:
        wrist = self.o[0] * self.base
        return np.r_[
            self.p[0] + self.o[0].apply(self.x[:3] + [0.002, 0, 0.006]),
            wrist.as_quat(scalar_first=True),
            self.x[6:],
        ]

    def command(self, frame: dict) -> np.ndarray:
        i = frame["tick"] // 5
        j = min((i + 1) // 2, len(self.pos) - 1)
        plate = rotation(frame["bodies"]["object_plate"][3:7])
        goal = self.r[j] * Rot.from_rotvec(NORMAL * self.spin[j])
        err = (goal.inv() * plate).as_rotvec()[1]
        value = np.clip(self.amplitude[i] - 0.58 * err, -0.12, 0.47)
        moving = self.rest[i] + value * self.drive[i]
        finger = self.fingers + self.active[i] * (moving - self.fingers)
        return np.r_[self.u[j], self.uw[j].as_quat(scalar_first=True), finger]
