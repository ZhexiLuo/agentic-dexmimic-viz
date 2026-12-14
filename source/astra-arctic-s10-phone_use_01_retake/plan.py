import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

ORDER = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
TIPS = np.arange(4, 21, 4)
FINGERS = ["thumb", "index", "middle", "ring", "pinky"]


def rotation(q):
    return R.from_quat(q, scalar_first=True)


def quat(r):
    return r.as_quat(scalar_first=True)


def smooth(x, sigma):
    return gaussian_filter1d(x, sigma, axis=0, mode="nearest")


class Hand:
    def __init__(self, model, side):
        m = self.m = model
        self.d = mj.MjData(m)
        self.side = side
        names = ["hand_C_MC"]
        for f in FINGERS:
            links = ["MC", "PP", "DP"] if f == "thumb" else ["PP", "MP", "DP"]
            names.extend(f + "_" + l for l in links + ["fingertip"])
        self.ids = [m.body(side + "_" + n).id for n in names]
        self.root = m.joint(side + "_wrist_joint").id
        a, b = m.jnt_qposadr[self.root], m.jnt_dofadr[self.root]
        self.q = self.d.qpos[a : a + 29]
        self.v = slice(b, b + 28)
        self.bounds = m.jnt_range[self.root + 1 : self.root + 23].T
        self.jac = np.empty((21, 3, m.nv))

    def points(self, q):
        self.q[:] = q
        mj.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.ids]

    def linearize(self):
        mj.mj_comPos(self.m, self.d)
        for j, i in zip(self.jac, self.ids):
            mj.mj_jacBody(self.m, self.d, j, None, i)
        return self.jac[:, :, self.v]

    def fit(self, y, init, steps=6, tip_weight=2.0, damp=0.012):
        q = init.copy()
        w = np.ones(21)
        w[TIPS] = tip_weight
        for _ in range(steps):
            e = y - self.points(q)
            J = self.linearize()
            A = (J * w[:, None, None]).reshape(-1, 28)
            H = A.T @ A + np.diag([0.002] * 3 + [damp**2] * 25)
            g = A.T @ (w[:, None] * e).ravel()
            g[6:] += 0.000012 * (init[7:] - q[7:])
            for _ in range(5):
                dx = np.linalg.solve(H, g)
                clipped = (q[7:] + dx[6:]).clip(*self.bounds) - q[7:]
                active = np.flatnonzero(abs(dx[6:] - clipped) > 1e-7)
                if not len(active):
                    break
                ids = active + 6
                g -= H[:, ids] @ clipped[active]
                H[ids, :] = H[:, ids] = 0
                H[ids, ids] = 1
                g[ids] = clipped[active]
            q[:3] += dx[:3]
            mj.mju_quatIntegrate(q[3:7], dx[3:6], 1.0)
            q[7:] = (q[7:] + dx[6:]).clip(*self.bounds)
        return q

    def track(self, targets):
        q = np.zeros(29)
        q[3] = 1
        q[7:] = (
            [1.0, 0, 0.3, 0, 0.3] + [0.3, 0, 0.4, 0.2] * 3 + [0.05, 0.3, 0, 0.4, 0.2]
        )
        p = [1, 5, 9, 13, 17]
        x = self.points(q)[p]
        y = targets[0]
        q[3:7] = quat(R.align_vectors(y[p] - y[0], x)[0])
        q[:3] = y[0]
        q = self.fit(y, q, 30)
        path = []
        for y in targets:
            q = self.fit(y, q)
            path.append(q)
        return np.array(path)


def reference(task, side):
    return task.demo.hands[side].joints_m[:, ORDER].astype(float)


def local(demo, part, y):
    p, q = demo.part_pose(part)
    return (y - p[:, None]) @ rotation(q).as_matrix()


def to_world(demo, part, path):
    p, q = demo.part_pose(part)
    r = rotation(q)
    out = path.copy()
    out[:, :3] = p + r.apply(path[:, :3])
    out[:, 3:7] = quat(r * rotation(path[:, 3:7]))
    return out


def build(task):
    m = mj.MjModel.from_xml_path(str(task.scene_xml))
    return np.stack(
        [Hand(m, s).track(reference(task, s)) for s in task.hand_sides], axis=1
    )
