from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation as R

MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
TIPS = np.arange(4, 21, 4)
# Distal shells and elastomers in the supplied right hand.
PADS = ((104, 106), (114, 116), (124, 126))


class Planner:
    def __init__(self, task_path: Path):
        self.task = h2r_io.load_task(task_path)
        self.m = mj.MjModel.from_xml_path(str(self.task.scene_xml))
        self.d = mj.MjData(self.m)
        self.d.qpos[:14] = np.concatenate(list(self.task.initial_object_state['object_roots'].values()))
        mj.mj_forward(self.m, self.d)
        self.center = self.d.xipos[2].copy()
        self.limits = self.m.actuator_ctrlrange[:22].T
        self.kp = self.m.actuator_gainprm[-22:, 0]
        self.sides = self.task.hand_sides
        self.refs = [self.task.demo.hands[s].joints_m[:, MANO] for s in self.sides]
        self.ids = []
        for s in self.sides:
            names = [s + '_hand_C_MC']
            for f in ['thumb', 'index', 'middle', 'ring', 'pinky']:
                for bone in (['MC', 'PP', 'DP', 'fingertip'] if f == 'thumb' else ['PP', 'MP', 'DP', 'fingertip']):
                    names.append(f'{s}_{f}_{bone}')
            self.ids.append(np.array([self.m.body(n).id for n in names]))

    def forward(self, side: int, pose: np.ndarray) -> np.ndarray:
        start = 14 + side * 29
        self.d.qpos[start:start + 29] = pose
        mj.mj_fwdPosition(self.m, self.d)
        self.dofs = slice(12 + 28 * side, 40 + 28 * side)
        return self.d.xpos[self.ids[side]]

    def jac(self, p: np.ndarray, body: int) -> np.ndarray:
        j = np.empty((3, self.m.nv))
        mj.mj_jac(self.m, self.d, j, None, p, body)
        return j[:, self.dofs]

    def gap(self, a: int, b: int) -> tuple:
        line = np.empty(6)
        dist = mj.mj_geomDistance(self.m, self.d, a, b, .08, line)
        return dist, a, b, line[:3], line[3:]

    def nearest(self, pad: tuple) -> tuple:
        return min(self.gap(i, j) for i in pad for j in range(17, 41))

    def gap_jac(self, gap: tuple) -> np.ndarray:
        dist, a, b, p, q = gap
        n = (q - p) / dist
        return n @ (self.jac(q, self.m.geom_bodyid[b]) - self.jac(p, self.m.geom_bodyid[a]))

    def constraints(self, side: int, pin: bool) -> tuple:
        rows, values = [], []
        first = self.ids[side][0] - 1
        last = self.ids[side][-1]
        for c in self.d.contact:
            a, b = c.geom
            i, j = self.m.geom_bodyid[[a, b]]
            if not (first <= i <= last or first <= j <= last):
                continue
            if pin and (i == 2 or j == 2) and any(max(a, b) in pad for pad in PADS):
                continue
            rows.append(c.frame[:3] @ (self.jac(c.pos, j) - self.jac(c.pos, i)))
            values.append(.0002 - c.dist)
        if pin:
            for pad in PADS:
                gap = self.nearest(pad)
                rows.append(self.gap_jac(gap))
                values.append(.0001 - gap[0])
        return rows, values

    def fit(self, side: int, pose: np.ndarray, ref: np.ndarray, weights: np.ndarray,
            steps: int, pin: bool = False) -> np.ndarray:
        pose = pose.copy()
        initial = pose[7:].copy()
        for k in range(steps):
            points = self.forward(side, pose)
            jac = np.vstack([self.jac(p, b) for p, b in zip(points, self.ids[side])])
            a = jac * np.repeat(weights, 3)[:, None]
            b = ((ref - points) * weights[:, None]).ravel()
            rows, values = self.constraints(side, pin)
            if rows:
                scale = min(50., 3. * 1.25**k)
                a = np.vstack([a, np.array(rows) * scale])
                b = np.r_[b, np.array(values) * scale]
            # Dampen the wrist twist and hinge increments separately.
            reg = np.diag([.08] * 3 + [.008] * 3 + [.006] * 22)
            a = np.vstack([a, reg, np.eye(28)[6:] * .003])
            b = np.r_[b, np.zeros(28), .003 * (initial - pose[7:])]
            bound = np.array([.025] * 3 + [.25] * 25) * max(.02, .85**(k-6))
            lo, hi = self.limits - pose[7:]
            delta = lsq_linear(a, b, bounds=(np.maximum(-bound, np.r_[[-1.]*6, lo]),
                                            np.minimum(bound, np.r_[[1.]*6, hi])), method='bvls').x
            v = np.zeros(self.m.nv)
            v[self.dofs] = delta
            mj.mj_integratePos(self.m, self.d.qpos, v, 1.)
            start = 14 + 29 * side
            pose = self.d.qpos[start:start + 29].copy()
        return pose

    def initial(self, side: int, ref: np.ndarray) -> np.ndarray:
        fingers = np.array([1.1, 0., .45, 0., .5] + [.6, 0., .8, .5] * 3 + [.1, .65, 0., .8, .5])
        pose = np.r_[ref[0], 1., 0., 0., 0., fingers]
        points = self.forward(side, pose)
        palm = [5, 9, 13, 17]
        rot, _ = R.align_vectors(ref[palm] - ref[0], points[palm] - points[0])
        pose[3:7] = rot.as_quat(scalar_first=True)
        return pose

    def grasp(self) -> np.ndarray:
        ref = self.refs[1][0].copy()
        theta = np.deg2rad([230., 95., 0.])
        radial = np.c_[np.cos(theta), np.sin(theta), np.zeros(3)]
        ref[TIPS[:3]] = self.center + .026 * radial + [0., 0., -.011]
        ref[TIPS[:3] - 1] = ref[TIPS[:3]] + .003 * radial + [0., 0., .026]
        ref[TIPS[3:], 2] = self.center[2] - .011
        weights = np.ones(21)
        weights[TIPS] = 3.
        weights[TIPS[:3]] = 6.
        weights[TIPS[:3] - 1] = 2.
        q = self.fit(1, self.initial(1, ref), ref, weights, 18)
        return self.fit(1, q, ref, weights, 30, True)
