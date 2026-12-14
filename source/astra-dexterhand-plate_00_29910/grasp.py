"""Solve a left-hand grasp in the plate frame. Distances are in metres."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

PADS = [[13, 15], [23, 25], [33, 35], [43, 45], [55, 57]]
SIGNS = np.array([1, -1, -1, -1, -1])
FINGERS = ["thumb", "index", "middle", "ring", "pinky"]
NORMAL = np.array([0, 1, 0])
BASE = Rot.from_matrix([[0, 0, 1], [1, 0, 0], [0, 1, 0]])


def vertices(model: mj.MjModel, geom: int) -> np.ndarray:
    mesh = model.geom_dataid[geom]
    start = model.mesh_vertadr[mesh]
    pts = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
    rot = Rot.from_quat(model.geom_quat[geom], scalar_first=True)
    return model.geom_pos[geom] + rot.apply(pts)


class Hand:
    def __init__(self, task: Path):
        self.m = mj.MjModel.from_xml_path(str(task / "scene.xml"))
        self.d = mj.MjData(self.m)
        self.d.qpos[:7] = [0, 0, 1, 1, 0, 0, 0]
        self.d.qpos[36:39] = [0.55, 0.25, 1.25]
        self.clouds = []
        for distal, pad in PADS:
            points = np.vstack([vertices(self.m, distal), vertices(self.m, pad)])
            self.clouds.append((self.m.geom_bodyid[distal], points))
        self.limits = self.m.jnt_range[2:24].T

    def update(self, x: np.ndarray) -> None:
        rot = Rot.from_rotvec(x[3:6]) * BASE
        self.d.qpos[7:36] = np.r_[
            x[:3] + [0, 0, 1], rot.as_quat(scalar_first=True), x[6:]
        ]
        mj.mj_forward(self.m, self.d)

    def support(self, i: int) -> np.ndarray:
        b, cloud = self.clouds[i]
        pts = cloud @ self.d.xmat[b].reshape(3, 3).T + self.d.xpos[b] - [0, 0, 1]
        v = pts[:, 1] * SIGNS[i]
        # Smooth the tangential contact location while retaining the exact support height.
        weights = np.exp((v.min() - v) * 7000)
        point = weights @ pts / weights.sum()
        point[1] = v.min() * SIGNS[i]
        return point

    def contacts(self) -> np.ndarray:
        return np.array([self.support(i) for i in range(5)])

    def solve(self) -> np.ndarray:
        start = np.r_[
            -0.128,
            0.043,
            0,
            0,
            0,
            -0.78,
            1.45,
            0.1,
            0.28,
            0,
            0.4,
            np.tile([0.18, 0, 1.0, 0.78], 3),
            0.1,
            0.25,
            0,
            1.1,
            0.9,
        ]
        goal = (
            np.array(
                [[-6, 5, -3], [0, -5, -29], [1, -5, -8], [-8, -5, 13], [-20, -5, 33]]
            )
            * 0.001
        )

        def cost(x: np.ndarray) -> np.ndarray:
            self.update(x)
            e = (self.contacts() - goal) * [800, 6000, 800]
            pen = np.zeros(self.m.ngeom)
            for c in self.d.contact:
                g, h = sorted(c.geom)
                pen[h] = min(pen[h], c.dist + (0.0005 if g == 3 else 0.0002))
            return np.r_[
                e.ravel(), pen * 5000, (x - start) * np.r_[[60] * 3, [3] * 3, [1] * 22]
            ]

        bound = np.ones(6) * 2
        sol = least_squares(
            cost,
            start,
            bounds=(
                np.r_[-bound, self.limits[0] + 0.01],
                np.r_[bound, self.limits[1] - 0.01],
            ),
            max_nfev=70,
        )
        self.update(sol.x)
        return sol.x


if __name__ == "__main__":
    hand = Hand(Path(sys.argv[1]))
    np.save(Path(__file__).with_name("grasp.npy"), hand.solve())
