import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

ids = [3, 5, 7, 8, 10, 12, 13, 14, 16, 18, 19, 20, 22, 24, 25, 26, 28, 31, 32, 33, 35]
tips = [4, 8, 12, 16, 20]
mano = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]


class Grasp:
    def __init__(self, task):
        self.m = mj.MjModel.from_xml_path(str(task.scene_xml))
        self.d = mj.MjData(self.m)
        self.d.qpos[:7] = [0, 0, 1.2, 1, 0, 0, 0]
        self.d.qpos[36:39] = [0, 0.5, 1.4]
        self.geoms = [i for i in range(4, 58) if self.m.geom_contype[i]]
        self.p, quat = task.demo.part_pose("cuboid")
        self.r = R.from_quat(quat[:, [1, 2, 3, 0]])
        self.x = task.demo.hands["left"].joints_m[:, mano]
        self.local = (self.x - self.p[:, None]) @ self.r.as_matrix()

    def positions(self, q: np.ndarray) -> np.ndarray:
        self.d.qpos[7:10] = q[:3]
        self.d.qpos[9] += 1.2
        self.d.qpos[10:14] = R.from_rotvec(q[3:6]).as_quat(scalar_first=True)
        self.d.qpos[14:36] = q[6:]
        mj.mj_fwdPosition(self.m, self.d)
        return self.d.xpos[ids] - [0, 0, 1.2]

    def distance(self, i: int) -> float:
        return mj.mj_geomDistance(self.m, self.d, 3, i, 0.08, None)

    def solve(self) -> np.ndarray:
        target = self.local[0].copy()
        target[0] = [-0.066, 0.016, 0.075]
        target[1:5] = (
            np.array([[-32, 5, 64], [5, -13, 53], [29, -18, 45], [44, -10, 25]]) * 0.001
        )
        target[8] = [0.054, 0.008, -0.012]
        for i, x in enumerate([25, -1, -27]):
            target[9 + 4 * i : 13 + 4 * i] = (
                np.array([[x - 20, 19, 0], [x, 17, -50], [x, -14, -50], [x, -12, -24]])
                * 0.001
            )
        weights = np.ones((21, 1))
        weights[tips] = 3
        weights[0] = 2
        bases = [5, 9, 13, 17]
        rotation = R.align_vectors(
            target[bases] - target[0], self.positions(np.zeros(28))[bases]
        )[0]
        q = np.r_[
            target[0],
            rotation.as_rotvec(),
            [1.2, -0.1, 0.65, 0, 0.3],
            [0.25, 0, 0.8, 1.15],
            [0.25, 0, 1.4, 1.25] * 2,
            0.1,
            0.25,
            0,
            1.4,
            1.25,
        ]
        bounds = np.vstack((np.tile([-4.0, 4.0], (6, 1)), self.m.jnt_range[2:24])).T

        def residual(v):
            xyz = self.positions(v)
            dist = np.array([self.distance(i) for i in self.geoms])
            contact = [min(dist[i], dist[i + 1]) for i in [3, 8, 13, 18, 24]]
            selfc = [c.dist for c in self.d.contact if min(c.geom) >= 4]
            d = np.sqrt(np.sum((xyz - self.local[0]) ** 2, axis=1) + 1e-6)
            err = [max(0, d.mean() - 0.036), max(0, d[tips].mean() - 0.024)]
            return np.r_[
                ((xyz - target) * weights).ravel(),
                (v[6:] - q[6:]) * 0.005,
                w * np.minimum(dist + 0.00015, 0.0),
                w * (np.array(contact) + 0.00015),
                w * np.linalg.norm(selfc),
                min(w * 2, 45) * np.array(err),
            ]

        for w in (0, 2, 12, 45):
            q = least_squares(residual, q, bounds=bounds, max_nfev=38).x
        return q

    def squeeze(self, q: np.ndarray) -> np.ndarray:
        self.positions(q)
        pair = np.empty(6)
        jac = np.zeros((3, self.m.nv))
        torque = np.zeros(22)
        for geom, force in zip([13, 23, 33, 43, 55], [5.0, -3.0, 2.0, 2.0, 2.0]):
            j = min([geom, geom + 2], key=self.distance)
            mj.mj_geomDistance(self.m, self.d, 3, j, 0.08, pair)
            mj.mj_jac(self.m, self.d, jac, None, pair[3:], self.m.geom_bodyid[j])
            torque += force * jac[1, 12:34]
        targets = q[6:] + torque / self.m.actuator_gainprm[:22, 0]
        return targets.clip(*self.m.actuator_ctrlrange[:22].T)
