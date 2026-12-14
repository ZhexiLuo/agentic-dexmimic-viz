import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
FINGERS = ["thumb", "index", "middle", "ring", "pinky"]


def quat(r: Rotation) -> np.ndarray:
    return np.roll(r.as_quat(), 1, axis=-1)


def rot(q: np.ndarray) -> Rotation:
    return Rotation.from_quat(np.roll(q, -1, axis=-1))


CONTACTS = [(7, [0.866, -0.5]), (11, [-0.866, -0.5]), (15, [0.0, 1.0])]


class Hand:
    def __init__(self, model: mj.MjModel, side: str):
        self.model = model
        self.data = mj.MjData(model)
        self.side = side
        names = ["hand_C_MC"]
        for finger in FINGERS:
            parts = ["MC", "PP"] if finger == "thumb" else ["PP", "MP"]
            names.extend(f"{finger}_{part}" for part in parts + ["DP", "fingertip"])
        self.ids = [model.body(f"{side}_{n}").id for n in names]
        start = model.joint(f"{side}_wrist_joint").qposadr[0]
        self.q = self.data.qpos[start : start + 29]
        self.bounds = model.actuator_ctrlrange.reshape(2, 22, 2)[int(side == "right")].T
        self.geo = self.vertices()

    def vertices(self) -> dict[int, np.ndarray]:
        m = self.model
        groups = {}
        for i, b in enumerate(m.geom_bodyid):
            name = m.body(b).name
            if not m.geom_contype[i] or not name.startswith(self.side):
                continue
            mesh = m.mesh(m.geom_dataid[i])
            start = mesh.vertadr[0]
            v = m.mesh_vert[start : start + mesh.vertnum[0]]
            points = rot(m.geom_quat[i]).apply(v) + m.geom_pos[i]
            groups.setdefault(b, []).append(points)
        return {b: np.vstack(v) for b, v in groups.items()}

    def points(self, x: np.ndarray) -> np.ndarray:
        self.q[:3] = x[:3]
        self.q[3:7] = quat(Rotation.from_rotvec(x[3:6]))
        self.q[7:] = x[6:]
        mj.mj_kinematics(self.model, self.data)
        return self.data.xpos[self.ids]

    def surface(self, body: int) -> np.ndarray:
        return (
            self.geo[body] @ self.data.xmat[body].reshape(3, 3).T + self.data.xpos[body]
        )

    def initial(self, target: np.ndarray) -> np.ndarray:
        x = np.zeros(28)
        x[6:11] = [1.1, 0, 0.5, 0, 0.4]
        x[11:23] = [0.5, 0, 0.8, 0.4] * 3
        x[-4:] = x[11:15]
        palm = [0, 5, 9, 13, 17]
        src = self.points(x)[palm]
        dst = target[palm]
        r, _ = Rotation.align_vectors(dst - dst.mean(0), src - src.mean(0))
        x[:3] = dst.mean(0) - r.apply(src.mean(0))
        x[3:6] = r.as_rotvec()
        return x

    def fit(self, target: np.ndarray, start=None, extra=None, steps=40) -> np.ndarray:
        x0 = self.initial(target) if start is None else start
        w = np.ones((21, 1))
        w[4::4] = 3

        def residual(x):
            tracking = (self.points(x) - target) * w
            penalty = [] if extra is None else extra(self)
            return np.concatenate((tracking.ravel(), 0.003 * (x[3:] - x0[3:]), penalty))

        bounds = [
            np.r_[np.full(6, sign * np.inf), lim]
            for sign, lim in zip([-1, 1], self.bounds)
        ]
        return least_squares(residual, x0, bounds=bounds, max_nfev=steps, ftol=1e-6).x


def grasp(hand: Hand, target: np.ndarray) -> np.ndarray:
    # All coordinates here are relative to the roll center in its initial world axes.
    goal = target.copy()
    goal[0] = [0.135, -0.005, 0.091]
    goal[4::4] = (
        np.array(
            [[58, -40, 1], [23, -13, 1], [-20, -10, 15], [0, 22, 21], [36, 33, 62]]
        )
        / 1000
    )
    goal[[7, 11, 15]] = np.array([[19, -14, 26], [-9, -6, 37], [9, 17, 43]]) / 1000
    goal[1:4] = np.array([[111, -33, 68], [84, -44, 38], [68, -46, 25]]) / 1000
    x = hand.initial(goal)
    x[6:11] = [1.25, 0.1, 0.5, 0, 0.2]
    x = hand.fit(goal, x)
    ids = hand.ids

    def clearance(h: Hand) -> np.ndarray:
        p = h.data.xpos[ids]
        v = []

        def line(i):
            pts = p[i : i + 4]
            return np.vstack((pts, (pts[1:] + pts[:-1]) / 2))

        for a in (5, 9, 13):
            d = np.linalg.norm(line(a)[:, None] - line(a + 4), axis=2)
            v.extend(np.minimum(d - 0.021, 0).ravel() * 4)
        v.extend(np.minimum(np.linalg.norm(p[[2, 3, 4], :2], axis=1) - 0.072, 0) * 6)
        v.extend(np.minimum(p[[1, 2, 3, 4], 2] + 0.010, 0) * 6)
        v.extend(np.minimum(p[[5, 6, 9, 10, 13, 14], 2] - 0.042, 0) * 6)
        # Keep the palm and thumb inside the near box wall.
        for b in ids[:3]:
            s = h.surface(b)[::15]
            v.append(8 * min(0, np.min(s @ [-0.38, 0.925, 0] + 0.102)))
        # Keep finger links inside the bore below the rim, near three opposing contacts.
        for i, d in CONTACTS:
            for k in (i - 1, i):
                s = h.surface(ids[k])[::2]
                r = np.linalg.norm(s[:, :2], axis=1)
                v.append(
                    12
                    * max(
                        0,
                        np.minimum(
                            r - (0.029 if k == i - 1 else 0.032), 0.035 - s[:, 2]
                        ).max(),
                    )
                )
            s = h.surface(ids[i])[::8]
            v.append(6 * (np.minimum(s[:, :2] @ d, 0.041 - s[:, 2]).max() - 0.031))
            v.append(2 * (p[i + 1, :2] @ [-d[1], d[0]]))
            v.append(8 * max(0, p[i + 1, 2] - 0.009))
        return np.array(v)

    return hand.fit(goal, x, extra=clearance, steps=90)
