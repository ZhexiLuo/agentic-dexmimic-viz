"""Object-frame hand fitting and contact placement."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R

ORDER = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
TIPS = np.arange(4, 21, 4)


def rotation(q: np.ndarray) -> R:
    return R.from_quat(q, scalar_first=True)


def quat(r: R) -> np.ndarray:
    return r.as_quat(scalar_first=True)


class Hand:
    def __init__(self, task, side: str):
        self.right = side == "right"
        self.model = a = mj.MjModel.from_xml_path(str(task.scene_xml))
        self.data = d = mj.MjData(a)
        d.qpos[7] = task.initial_object_state["object_joints"]["toothpaste_cap_hinge"]
        self.offset = 44 if self.right else 15
        # The scene has two free objects and a hinge before the two hand blocks.
        self.vel = 41 if self.right else 13
        self.start = 38 if self.right else 4
        self.ids = (
            np.array(
                [
                    1,
                    3,
                    5,
                    6,
                    8,
                    10,
                    11,
                    12,
                    14,
                    16,
                    17,
                    18,
                    20,
                    22,
                    23,
                    24,
                    26,
                    29,
                    30,
                    31,
                    33,
                ]
            )
            + self.start
        )
        self.lo, self.hi = a.actuator_ctrlrange[:22].T
        self.demo = task.demo
        self.human = self.demo.hands[side].joints_m[:, ORDER]
        self.name = self.demo.part_order[2 if self.right else 0]
        self.pos, q = self.demo.part_pose(self.name)
        self.rot = rotation(q)
        self.obj = 3 if self.right else 1
        self.parts = np.where((a.geom_bodyid == self.obj) & (a.geom_contype > 0))[0]
        self.geoms = np.where(
            (a.geom_bodyid >= self.start)
            & (a.geom_bodyid < self.start + 34)
            & (a.geom_contype > 0)
        )[0]
        self.geom = {
            (a.geom(i).name or a.body(a.geom_bodyid[i]).name)[len(side) + 1 :]: i
            for i in self.geoms
        }
        d.qpos[8:15] = [0, 0, 1, 1, 0, 0, 0] if self.right else [1, 0, 1, 1, 0, 0, 0]
        d.qpos[:7] = [-1, 0, 1, 1, 0, 0, 0] if self.right else [0, 0, 1, 1, 0, 0, 0]
        self.origin = np.array([0, 0, 1.0])
        self.ref = self.local(100 if self.right else 0)
        # Normalize the wrist translations, rotations and finger increments separately.
        self.scale = np.r_[np.ones(3) * 0.001, np.ones(3) * 0.01, np.ones(22) * 0.03]

    def local(self, i: int) -> np.ndarray:
        return self.rot[i].inv().apply(self.human[i] - self.pos[i])

    def fk(self, q: np.ndarray) -> np.ndarray:
        d = self.data
        d.qpos[self.offset : self.offset + 29] = q
        d.qpos[self.offset : self.offset + 3] += self.origin
        mj.mj_fwdPosition(self.model, d)
        return d.xpos[self.ids] - self.origin

    def jac(self, pos: np.ndarray, body: int) -> np.ndarray:
        j = np.empty((3, self.model.nv))
        mj.mj_jac(self.model, self.data, j, None, pos, body)
        return j[:, self.vel : self.vel + 28]

    def initial(self) -> np.ndarray:
        fingers = (
            [1.2, 0, 0.6, 0, 0.4] + [0.8, 0, 1.25, 0.7] * 3 + [0.1, 0.8, 0, 1.25, 0.7]
        )
        r = R.from_euler("x", 55 if self.right else -65, degrees=True)
        return np.r_[self.ref[0], quat(r), fingers]

    def update(self, q: np.ndarray, dx: np.ndarray) -> np.ndarray:
        r = rotation(q[3:7]) * R.from_rotvec(dx[3:6])
        return np.r_[
            q[:3] + dx[:3],
            quat(r),
            (q[7:] + dx[6:]).clip(self.lo + 0.0001, self.hi - 0.0001),
        ]

    def fit(
        self,
        q: np.ndarray,
        target: np.ndarray,
        steps: int,
        pads=None,
        touch=None,
        avoid=True,
        damping=1.0,
    ) -> np.ndarray:
        d, a = self.data, self.model
        w = np.ones(21)
        w[TIPS] = 2
        for _ in range(steps):
            points = self.fk(q)
            res = list((points - target) * w[:, None])
            jac = [self.jac(d.xpos[i], i) * v for i, v in zip(self.ids, w)]
            for name, (xyz, weight) in (pads or {}).items():
                g = self.geom[name]
                res.append(
                    (d.geom_xpos[g] - self.origin - np.array(xyz) * 0.001) * weight
                )
                jac.append(self.jac(d.geom_xpos[g], a.geom_bodyid[g]) * weight)
            if avoid:
                self.contacts(res, jac, touch or {})
            mat = np.vstack(jac) * self.scale * 1000
            rhs = -np.concatenate(res) * 1000
            # Re-solve with clamped joints held near zero increment.
            active = np.ones(28)
            for _ in range(6):
                step = np.linalg.solve(
                    mat.T @ mat + np.diag(damping * active), mat.T @ rhs
                )
                hits = ((q[7:] <= self.lo + 0.0002) & (step[6:] < 0)) | (
                    (q[7:] >= self.hi - 0.0002) & (step[6:] > 0)
                )
                if np.all(active[6:][hits] > 1):
                    break
                active[6:][hits] = 1e6
            q = self.update(q, self.scale * step / max(1, abs(step).max() / 6))
        return q

    def nearest(self, g: int) -> tuple[np.ndarray, np.ndarray, float]:
        a, d = self.model, self.data
        pts = np.empty(6)
        dist, i = min(
            (mj.mj_geomDistance(a, d, k, g, 0.2, None), k) for k in self.parts
        )
        mj.mj_geomDistance(a, d, i, g, 0.2, pts)
        return pts[3:], (pts[3:] - pts[:3]) / dist, dist

    def contacts(self, res, jac, touch: dict) -> None:
        d, a = self.data, self.model
        for c in d.contact:
            i, j = c.geom
            if not (self.geoms[0] <= max(i, j) <= self.geoms[-1]):
                continue
            b1, b2 = a.geom_bodyid[[i, j]]
            weight = 14 if min(b1, b2) > 3 else 20
            res.append(
                np.array([(c.dist + (0.00045 if min(b1, b2) <= 3 else 0)) * weight])
            )
            jac.append(
                weight * c.frame[:3] @ (self.jac(c.pos, b2) - self.jac(c.pos, b1))
            )
        for name, depth in touch.items():
            g = self.geom[name]
            pos, normal, dist = self.nearest(g)
            res.append(np.array([(dist - depth * 0.001) * 15]))
            jac.append(15 * normal @ self.jac(pos, a.geom_bodyid[g]))

    def solve(self) -> np.ndarray:
        """Fit to MANO first, then bring the selected pads to the object surface."""
        q = self.fit(self.initial(), self.ref, 35, avoid=False)
        if self.right:
            pads = {
                "thumb_elastomer": ([0, 10, -58], 6),
                "index_elastomer": ([0, -9, -45], 6),
                "middle_elastomer": ([0, -8, -75], 6),
            }
            self.forces = {
                "thumb_elastomer": 2.8,
                "index_elastomer": 1.5,
                "middle_elastomer": 1.3,
            }
        else:
            pads = {
                "thumb_elastomer": ([19, -17, -5], 3),
                "index_elastomer": ([20, 5, -1], 2),
                "middle_elastomer": ([18, 0, -24], 2),
                "ring_elastomer": ([14, 5, -46], 2),
                "pinky_elastomer": ([10, 8, -67], 2),
            }
            self.forces = {
                "hand_C_MC": 5,
                "thumb_elastomer": 3.5,
                "index_elastomer": 2.5,
                "middle_elastomer": 2,
                "ring_elastomer": 1,
                "pinky_elastomer": 0.5,
            }
        q = self.fit(q, self.ref, 35, pads)
        return self.fit(
            q, self.ref, 60, pads, {name: -0.35 for name in self.forces}, damping=4
        )

    def squeeze(self, q: np.ndarray, spread=0.0) -> np.ndarray:
        self.fk(q)
        # Project a pad opening distance or a preload force onto finger joints.
        delta = np.zeros(22)
        for name, force in self.forces.items():
            g = self.geom[name]
            pos, normal, _ = self.nearest(g)
            j = self.jac(pos, self.model.geom_bodyid[g])[:, 6:]
            a = j.T @ normal
            if spread:
                delta += a * spread / (a @ a + 1e-6)
            else:
                delta -= force * a / self.model.actuator_gainprm[:22, 0]
        return (q[7:] + delta).clip(self.lo, self.hi)
