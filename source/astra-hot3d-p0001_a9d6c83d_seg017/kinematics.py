from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as Rot

MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
TIPS = np.arange(4, 21, 4)
DIGITS = ("thumb", "index", "middle", "ring", "pinky")


def quat(r: Rot) -> np.ndarray:
    return r.as_quat(scalar_first=True)


def rot(q: np.ndarray) -> Rot:
    return Rot.from_quat(q, scalar_first=True)


class Scene:
    def __init__(self, path: Path):
        task = h2r_io.load_task(path)
        self.m = mj.MjModel.from_xml_path(str(task.scene_xml))
        self.d = mj.MjData(self.m)
        self.p, q = task.demo.part_pose("target")
        self.r = rot(q)
        self.com = self.m.body("object_target").ipos.copy()
        self.ref = np.array([task.demo.hands[s].joints_m[:, MANO] for s in task.hand_sides])
        self.local = (self.ref - self.p[:, None]) @ self.r.as_matrix()
        self.hands = [Hand(self, i, side) for i, side in enumerate(task.hand_sides)]


class Hand:
    def __init__(self, scene: Scene, index: int, side: str):
        self.scene = scene
        self.i = index
        self.side = side
        self.m = scene.m
        self.d = mj.MjData(self.m)
        self.q = slice(7 + index * 29, 36 + index * 29)
        self.v = slice(6 + index * 28, 34 + index * 28)
        self.ctrl = slice(index * 22, index * 22 + 22)
        self.limits = self.m.actuator_ctrlrange[self.ctrl].T
        names = ["hand_C_MC"]
        for finger in DIGITS:
            links = ("MC", "PP", "DP") if finger == "thumb" else ("PP", "MP", "DP")
            names.extend(f"{finger}_{link}" for link in (*links, "fingertip"))
        self.ids = [self.m.body(f"{side}_{name}").id for name in names]
        self.d.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
        self.d.qpos[7:10] = [1, 0, 0]
        self.d.qpos[36:39] = [1, 0, 0]
        self.geoms = [
            i
            for i in range(self.m.ngeom)
            if self.m.geom(i).contype[0] and self.m.body(self.m.geom_bodyid[i]).name.startswith(side)
        ]
        self.obj = [i for i in range(self.m.ngeom) if self.m.geom(i).name.startswith("target_collision_")]
        self.jac = np.empty((3, self.m.nv))

    def forward(self, q: np.ndarray) -> np.ndarray:
        self.d.qpos[self.q] = q
        mj.mj_kinematics(self.m, self.d)
        mj.mj_comPos(self.m, self.d)

        return self.d.xpos[self.ids]

    def jacobian(self, body: int, point: np.ndarray) -> np.ndarray:
        mj.mj_jac(self.m, self.d, self.jac, None, point, body)
        return self.jac[:, self.v].copy()

    def update(self, q: np.ndarray, step: np.ndarray) -> np.ndarray:
        r = rot(q[3:7]) * Rot.from_rotvec(step[3:6])
        return np.r_[q[:3] + step[:3], quat(r), (q[7:] + step[6:]).clip(*self.limits)]

    def fit(
        self,
        q: np.ndarray,
        target: np.ndarray,
        weights: np.ndarray,
        iterations: int,
        contacts: dict | None = None,
        prior=None,
    ) -> np.ndarray:
        w = np.repeat(weights, 3)
        damping = np.diag([0.1] * 3 + [0.012] * 3 + [0.009] * 22)
        for _ in range(iterations):
            x = self.forward(q)
            j = np.vstack([self.jacobian(b, p) for b, p in zip(self.ids, x)])
            a, y = j * w[:, None], (target - x).ravel() * w
            if contacts is not None:
                extra, goal = self.contact_rows(contacts)
                a, y = np.vstack([a, *extra]), np.r_[y, goal]
            mat, rhs = a.T @ a + damping**2, a.T @ y
            if prior is not None:
                reg, anchor = prior
                mat[6:, 6:] += np.diag(reg**2)
                rhs[6:] += reg**2 * (anchor - q[7:])
            step = np.linalg.solve(mat, rhs)
            for _ in range(3):
                clipped = (q[7:] + step[6:]).clip(*self.limits) - q[7:]
                fixed = np.flatnonzero(abs(clipped - step[6:]) > 1e-8) + 6
                if not len(fixed):
                    break
                mat[fixed] = np.eye(28)[fixed]
                rhs[fixed] = clipped[fixed - 6]
                step = np.linalg.solve(mat, rhs)
            q = self.update(q, step * min(0.75, 0.3 / max(0.001, abs(step[3:]).max())))
        return q

    def contact_rows(self, contacts: dict) -> tuple[list, list]:
        m, d = self.m, self.d
        mj.mj_fwdPosition(m, d)
        rows, goals = [], []
        line = np.empty(6)
        for digit, depth in contacts.items():
            best = 0.15
            for g in self.geoms:
                if not m.geom(g).name.startswith(self.side + "_" + digit + "_"):
                    continue
                if not m.geom(g).name.endswith(("DP", "elastomer", "MP")):
                    continue
                for obj in self.obj:
                    dist = mj.mj_geomDistance(m, d, g, obj, max(best, 0.001), line)
                    if dist < best:
                        best, part, pts = dist, g, line.copy()
            normal = (pts[3:] - pts[:3]) / best
            rows.append(9 * normal @ self.jacobian(m.geom_bodyid[part], pts[:3]))
            goals.append(9 * (best - depth))
        for c in d.contact:
            a, b = c.geom
            # The local grasp frame is at the origin. Ignore the world floor and table here.
            if min(a, b) < 2 or (a not in self.geoms and b not in self.geoms):
                continue
            delta = 0.0002
            if a in self.obj or b in self.obj:
                delta = -0.0002
            if c.dist < delta:
                diff = self.jacobian(m.geom_bodyid[b], c.pos) - self.jacobian(m.geom_bodyid[a], c.pos)
                rows.append(12 * c.frame[:3] @ diff)
                goals.append(12 * (delta - c.dist))
        return rows, goals


def grasp(hand: Hand) -> np.ndarray:
    """Solve one opposition grasp in the object frame for this hand."""
    left = hand.i == 0
    sign = 1 if left else -1
    y, z0, alpha, thumb = (0.051, 0.009, 0.025, 0.006) if left else (0.040, 0.014, 0.023, 0.005)
    r = Rot.from_rotvec([0, 0.86 * sign, 0]) * Rot.from_euler("z", np.pi if left else 0)
    q = np.r_[
        -0.069 * sign - 0.006,
        y,
        -0.113,
        quat(r),
        1.55,
        0.12,
        0.48,
        0,
        0.55,
        [0, 0, 0.68, 0.85] * 3,
        0.1,
        0,
        0,
        0.68,
        0.85,
    ]
    target = hand.scene.local[hand.i, 50 if left else 124].copy()
    if left:
        target = (target + hand.scene.local[0, 15]) / 2
    else:
        target[:, 1] -= 0.015
        turn = Rot.from_rotvec([-0.15, -0.025, -0.35])
        wanted = hand.scene.local[1, 116] - hand.scene.com - [0.004, -0.023, 0.011]
        target += 0.35 * (turn.inv().apply(wanted) + hand.scene.com - target)
    target[TIPS, 0] = -0.006 + sign * np.array([-0.033, 0.033, 0.033, 0.033, 0.033])
    target[TIPS, 1] = y + np.array([-0.004, 0.031, 0.010, -0.011, -0.032])
    target[TIPS, 2] = [thumb, z0, z0, z0, z0 - 0.008]
    weights = np.full(21, 0.32)
    weights[TIPS] = 1.6
    prior = (alpha * np.r_[1, 2, 1, 1, 0.7, [1, 2, 0.6, 0.5] * 3, 1, 1, 2, 0.6, 0.5], q[7:])
    q = hand.fit(q, target, weights, 10, prior=prior)
    return hand.fit(q, target, weights, 18, dict.fromkeys(DIGITS, 0.0001), prior)
