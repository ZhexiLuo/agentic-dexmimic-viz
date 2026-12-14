import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]


def rotation(q):
    return Rotation.from_quat(np.roll(q, -1, axis=-1))


def quat(r):
    return np.roll(r.as_quat(), 1, axis=-1)


class Hand:
    """Fit a 29-component wrist and finger pose in the initial scene."""

    def __init__(self, task, side):
        self.m = m = mj.MjModel.from_xml_path(str(task.scene_xml))
        self.d = mj.MjData(m)
        self.side = side
        self.q = m.joint(side + "_wrist_joint").qposadr[0]
        self.v = m.joint(side + "_wrist_joint").dofadr[0]
        self.d.qpos[[16, 45]] = 2
        names = ["hand_C_MC", "thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"]
        names += [
            f"{finger}_{link}"
            for finger in ["index", "middle", "ring", "pinky"]
            for link in ["PP", "MP", "DP", "fingertip"]
        ]
        self.ids = [m.body(side + "_" + n).id for n in names]
        self.target = task.demo.hands[side].joints_m[:, MANO].astype(float)
        self.op, oq = task.demo.part_pose(task.demo.part_order[int(side == "right")])
        self.orot = rotation(oq)
        self.ref = (self.target - self.op[:, None]) @ self.orot.as_matrix() @ self.orot[
            0
        ].as_matrix().T + self.op[0]
        self.bounds = m.jnt_range[m.joint(side + "_wrist_joint").id + 1 :][:22].T

    def fk(self, x: np.ndarray) -> np.ndarray:
        self.d.qpos[self.q : self.q + 29] = x
        mj.mj_fwdPosition(self.m, self.d)
        return self.d.xpos[self.ids].copy()

    def initial(self) -> np.ndarray:
        fingers = (
            [1.15, 0, 0.5, 0, 0.5] + [0.85, 0, 1.1, 0.6] * 3 + [0.1, 0.85, 0, 1.1, 0.6]
        )
        target = self.ref.mean(0)
        rest = self.fk(np.r_[0, 0, 0, 1, 0, 0, 0, fingers])
        rot = Rotation.align_vectors(target[1:] - target[0], rest[1:])[0]
        return np.r_[target[0], quat(rot), fingers]

    def solve(
        self,
        x0: np.ndarray,
        target: np.ndarray,
        touch=(),
        clearance: float = 0.2,
        weight: float = 1.0,
    ) -> np.ndarray:
        """Damped IK with signed contact targets and clearance expressed in mm."""
        m, d = self.m, self.d
        J = np.zeros((3, m.nv))
        w = np.ones((21, 1))
        w[4::4] = 2.5
        lo, hi = self.bounds
        x = x0.copy()

        def point_jac(b, p):
            mj.mj_jac(m, d, J, None, p, b)
            return J[:, self.v : self.v + 28].copy()

        for k in range(65):
            points = self.fk(x)
            jac = []
            for i, b in enumerate(self.ids):
                jac.extend(w[i] * point_jac(b, points[i]))
            err = ((target - points) * w).ravel().tolist()
            for c in d.contact:
                b1, b2 = m.geom_bodyid[c.geom]
                if max(b1, b2) < self.ids[0]:
                    continue
                if c.dist * 1000 > clearance:
                    continue
                a = 12 * weight
                jac.append(
                    a * c.frame[:3] @ (point_jac(b2, c.pos) - point_jac(b1, c.pos))
                )
                err.append(a * (clearance * 0.001 - c.dist))
            for g, h, depth in touch:
                segment = np.zeros(6)
                dist = mj.mj_geomDistance(m, d, g, h, 0.2, segment)
                n = (segment[3:] - segment[:3]) / dist
                b1, b2 = m.geom_bodyid[[g, h]]
                a = 25 * weight
                jac.append(
                    a * n @ (point_jac(b2, segment[3:]) - point_jac(b1, segment[:3]))
                )
                err.append(a * (depth * 0.001 - dist))
            reg = np.r_[[0.12] * 3, [0.012] * 3, [0.007] * 22]
            damp = np.r_[[0.6] * 3, [0.06] * 3, [0.023] * 22]
            change = np.r_[
                x0[:3] - x[:3],
                (rotation(x[3:7]).inv() * rotation(x0[3:7])).as_rotvec(),
                x0[7:] - x[7:],
            ]
            H = np.array(jac)
            lhs = H.T @ H + np.diag(reg**2 + damp**2)
            rhs = H.T @ err + reg**2 * change
            delta = np.linalg.solve(lhs, rhs)
            # Pin finger joints that hit a limit and re-solve for the remaining coordinates.
            for _ in range(12):
                pin = (x[7:] + delta[6:] < lo) | (x[7:] + delta[6:] > hi)
                pin = np.flatnonzero(pin) + 6
                if not len(pin):
                    break
                off = np.clip(x[7:] + delta[6:], lo, hi) - x[7:]
                rhs -= lhs[:, pin] @ off[pin - 6]
                lhs[pin] = 0
                lhs[:, pin] = 0
                lhs[pin, pin] = 1
                rhs[pin] = off[pin - 6]
                delta = np.linalg.solve(lhs, rhs)
            step = 0.65 if k < 48 else 0.25
            x[:3] += step * delta[:3]
            x[3:7] = quat(rotation(x[3:7]) * Rotation.from_rotvec(step * delta[3:6]))
            x[7:] = np.clip(x[7:] + step * delta[6:], lo, hi)
        return x
