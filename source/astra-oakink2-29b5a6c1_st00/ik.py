from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R


def rot(q):
    return R.from_quat(q, scalar_first=True)


def quat(r):
    return r.as_quat(scalar_first=True)


def landmarks(side):
    digits = ["thumb", "index", "middle", "ring", "pinky"]
    names = ["hand_C_MC"]
    for i in [1, 2, 4, 3, 0]:
        for segment in ["MC", "PP", "DP"] if i == 0 else ["PP", "MP", "DP"]:
            names.append(f"{digits[i]}_{segment}")
    names.extend(f"{digit}_fingertip" for digit in digits)
    return [f"{side}_{name}" for name in names]


class Hand:
    def __init__(self, task_path: Path, side: str):
        task = h2r_io.load_task(task_path)
        self.m = m = mj.MjModel.from_xml_path(str(task_path / "scene.xml"))
        # Activate near contacts for IK only. The server uses its original scene.
        m.geom_margin[:] = 0.002
        self.d = mj.MjData(m)
        self.i = i = task.hand_sides.index(side)
        self.ids = [m.body(n).id for n in landmarks(side)]
        self.q = self.d.qpos[14 + 29 * i : 43 + 29 * i]
        self.v = slice(12 + 28 * i, 40 + 28 * i)
        self.bounds = m.actuator_ctrlrange[22 * i : 22 * (i + 1)].T
        self.h = task.demo.hands[side].joints_m
        self.p, q = task.demo.part_pose(task.demo.part_order[i])
        self.r = rot(q)
        self.local = (self.h - self.p[:, None]) @ self.r.as_matrix()
        self.d.qpos[:14] = np.concatenate(list(task.initial_object_state["object_roots"].values()))
        self.d.qpos[14 + 29 * (1 - i) : 17 + 29 * (1 - i)] = [0, 0, 3]
        self.jac = np.zeros((3, m.nv))

    def fk(self, x):
        self.q[:] = x
        mj.mj_kinematics(self.m, self.d)
        mj.mj_comPos(self.m, self.d)
        return self.d.xpos[self.ids]

    def point_jac(self, pos, body):
        mj.mj_jac(self.m, self.d, self.jac, None, pos, body)
        return self.jac[:, self.v]

    def solve(self, start, points, weight, reg=0.003, clearance=None):
        """Bounded IK using world landmarks and contact normal Jacobians."""
        m, d = self.m, self.d
        lower, upper = self.bounds
        ref = np.r_[start[:3] * 10, np.zeros(3), start[7:]]
        base = rot(start[3:7])

        def pose(x):
            return np.r_[x[:3] * 0.1, quat(base * R.from_rotvec(x[3:6])), x[6:]]

        def cost(x):
            actual = self.fk(pose(x))
            jac = np.concatenate([self.point_jac(p, b).copy() for p, b in zip(actual, self.ids)])
            err = [(actual - points).ravel() * np.repeat(weight, 3)]
            rows = [jac * np.repeat(weight, 3)[:, None]]
            if clearance is not None:
                mj.mj_fwdPosition(m, d)
                for c in d.contact:
                    a, b = m.geom_bodyid[c.geom]
                    gap = clearance(a, b)
                    if gap is not None and c.dist < gap:
                        grad = self.point_jac(c.pos, b).copy() - self.point_jac(c.pos, a)
                        rows.append((c.frame[:3] @ grad)[None] * 8)
                        err.append([8 * (c.dist - gap)])
            # Keep the least-squares residual length fixed as contacts change.
            rows.append(np.zeros((128 - len(rows), 28)))
            err.append(np.zeros(128 - len(err)))
            j = np.vstack(rows)
            j[:, :3] *= 0.1
            u = x[3:6]
            theta = np.linalg.norm(u)
            if theta > 1e-6:
                k = np.cross(np.eye(3), u / theta)
                j[:, 3:6] = j[:, 3:6] @ (
                    np.eye(3) - (1 - np.cos(theta)) / theta * k + (1 - np.sin(theta) / theta) * k @ k
                )
            cost.j = np.vstack((j, np.eye(28) * reg))
            return np.concatenate((*err, reg * (x - ref)))

        sol = least_squares(
            cost,
            ref,
            jac=lambda x: cost.j,
            bounds=(np.r_[[-np.inf] * 6, lower], np.r_[[np.inf] * 6, upper]),
            max_nfev=65,
            gtol=1e-7,
        )
        return pose(sol.x)
