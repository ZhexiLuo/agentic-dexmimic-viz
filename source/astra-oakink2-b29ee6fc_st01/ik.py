import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
FINGERS = ["thumb", "index", "middle", "ring", "pinky"]
BASE = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
TIPS = np.arange(4, 21, 4)


def quat(rot):
    return rot.as_quat(scalar_first=True)


def rot(q):
    return Rotation.from_quat(q, scalar_first=True)


def frame(z):
    return Rotation.from_euler("z", z, degrees=True) * Rotation.from_matrix(BASE)


def keypoints(model, side):
    names = ["hand_C_MC"]
    for finger in FINGERS:
        links = ["MC", "PP", "DP"] if finger == "thumb" else ["PP", "MP", "DP"]
        names.extend(f"{finger}_{link}" for link in links + ["fingertip"])
    return np.array([model.body(f"{side}_{name}").id for name in names])


class IK:
    def __init__(self, task, side):
        self.m = m = mj.MjModel.from_xml_path(str(task.scene_xml))
        self.d = mj.MjData(m)
        self.ids = keypoints(m, side)
        self.ref = task.demo.hands[side].joints_m[:, MANO] * 1000
        self.start = 14 if side == "left" else 43
        self.v = 12 if side == "left" else 40
        self.lo, self.hi = m.actuator_ctrlrange[:22].T
        self.d.qpos[[16, 45]] = 2
        self.m.geom_margin[:] = 0.0015

    def fk(self, u):
        m, d = self.m, self.d
        d.qpos[self.start : self.start + 29] = np.r_[
            u[:3] * 0.001, quat(Rotation.from_rotvec(u[3:6])), u[6:]
        ]
        mj.mj_fwdPosition(m, d)
        return d.xpos[self.ids] * 1000

    def solve(self, u, goal, w, reg, clearance=0.5, penalty=10, n=60):
        m, d = self.m, self.d
        initial = u.copy()
        w = np.broadcast_to(np.asarray(w).reshape(-1, 1), (21, 3))
        jac = np.zeros((3, m.nv))

        def residual(u):
            pos = self.fk(u)
            out = np.zeros(200)
            diff = []
            for c in d.contact:
                if not any(
                    self.ids[0] <= m.geom_bodyid[i] <= self.ids[-1] for i in c.geom
                ):
                    continue
                dist = 1000 * c.dist - clearance
                if dist < 0:
                    diff.append(
                        (dist, c.pos.copy(), c.frame[:3].copy(), m.geom_bodyid[c.geom])
                    )
            out[: len(diff)] = [penalty * c[0] for c in diff]
            self.diff = diff
            return np.r_[((pos - goal) * w).ravel(), (u - initial) * reg, out]

        def derivative(u):
            result = np.zeros((291, 28))

            def row(i, point):
                mj.mj_jac(m, d, jac, None, point, i)
                return jac[:, self.v : self.v + 28].copy()

            for j, i in enumerate(self.ids):
                result[3 * j : 3 * j + 3] = row(i, d.xpos[i]) * w[j][:, None]
            for j, (_, p, norm, (a, b)) in enumerate(self.diff):
                result[91 + j] = penalty * norm @ (row(b, p) - row(a, p))
            result[:, 3:] *= 1000
            r = u[3:6]
            # Map derivatives of the rotation vector to body angular velocity.
            skew = np.cross(np.eye(3), r)
            t = np.linalg.norm(r)
            result[:, 3:6] = result[:, 3:6] @ (
                np.eye(3)
                - (1 - np.cos(t)) / t**2 * skew
                + (t - np.sin(t)) / t**3 * skew @ skew
            )
            result[63:91] = np.diag(reg)
            return result

        bounds = (np.r_[[-np.inf] * 6, self.lo], np.r_[[np.inf] * 6, self.hi])
        return least_squares(
            residual,
            u.clip(*bounds),
            jac=derivative,
            bounds=bounds,
            max_nfev=n,
            ftol=1e-6,
        ).x
