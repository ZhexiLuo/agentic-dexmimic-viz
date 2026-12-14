"""Left-hand in-hand rotation by walking the fingers around a cylindrical rim."""

import mujoco as mj
import numpy as np
from grasp import KEY, Rot, basis, quat, rot
from scipy.ndimage import gaussian_filter1d

CONTACT_MM = np.array(
    [[-5, -14, 50], [-37, -15, -33], [-16, -9, -47], [5, -5, -50], [37, 12, -33]]
)
PHASES = np.array([0, 0.25, 0.5, 0.75, 1]) * np.pi


def motion_map(
    m: mj.MjModel, data: mj.MjData, frame: Rot, center: np.ndarray
) -> np.ndarray:
    jacobian = np.zeros((3, m.nv))
    mapping = np.zeros((5, 22, 3))
    for i, (g, point) in enumerate(zip([38, 44, 54, 64, 78], CONTACT_MM)):
        p = point * 0.001
        normal = p.copy()
        normal[1] = 0.0
        normal /= np.linalg.norm(normal)
        # Rows express tangential, inward and axial displacements in the ring frame.
        axes = np.array([np.cross([0, 1, 0], normal), -normal, [0.0, 1.0, 0.0]])
        mj.mj_jac(m, data, jacobian, None, center + frame.apply(p), m.geom_bodyid[g])
        jac = axes @ frame.as_matrix().T @ jacobian[:, 12:34]
        mapping[i] = jac.T @ np.linalg.inv(
            jac @ jac.T + np.diag([0.003, 0.003, 0.018]) ** 2
        )
    mapping[:, :, 2] *= 0.018 / 0.010
    return mapping


class Controller:
    def __init__(
        self, m: mj.MjModel, p: np.ndarray, r: Rot, ref: np.ndarray, q: np.ndarray
    ):
        self.grasp = q
        self.bounds = m.actuator_ctrlrange[:22]
        self.frame = basis(r[0])
        self.local = rot(q[3:7])
        self.rotation = r
        self.position = gaussian_filter1d(p, 3, axis=0)
        self.axis = gaussian_filter1d(-r.as_matrix()[:, :, 1], 6, axis=0)
        self.tips = gaussian_filter1d(ref[:, 4::4].mean(1), 1.5, axis=0)
        self.initial = np.r_[
            p[0] + self.frame.apply(q[:3]), quat(self.frame * self.local), q[7:]
        ]
        data = mj.MjData(m)
        data.qpos[7:36] = self.initial
        mj.mj_forward(m, data)
        self.mapping = motion_map(m, data, self.frame, p[0])
        self.local_tips = self.frame.inv().apply(data.xpos[KEY[4::4]] - p[0]).mean(0)
        self.phase = 0.0
        self.drift = np.zeros(3)
        self.tilt = np.zeros(3)
        self.error = 0.0
        self.axis_error = np.zeros(3)

    def fingers(self, tick: int) -> np.ndarray:
        speed = np.clip(0.55 + 3 * self.error, 0.0, 1.0)
        boost = np.clip((self.error - 0.1) * 5, 0, 1)
        self.phase += 0.01 * 2 * np.pi * (4.0 + 0.5 * boost) * speed
        phase = self.phase + PHASES
        tangent = (6.0 + boost) * np.sin(phase) * speed
        pressure = 1.5 * np.array([1.4, 0.7, 0.65, 0.65, 0.8]) + (
            4.0 + 0.5 * boost
        ) * np.cos(phase + 0.25)
        pressure += np.array([0, -1, -0.4, 0.2, 1]) * np.clip(
            0.45 * self.drift[0], -4, 4
        )
        # An axial shift at each contact corrects both translation and tilt.
        axial = (
            -3.8 * np.clip((tick - 45) / 240, 0, 1)
            + 0.8 * self.drift[1]
            + 0.85 * np.clip((tick - 2800) / 150, 0, 1) * max(0.0, self.drift[1] - 7.0)
            + 0.8
            * (
                self.axis_error[2] * CONTACT_MM[:, 0]
                - self.axis_error[0] * CONTACT_MM[:, 2]
            )
        )
        motion = np.column_stack(
            [tangent, pressure, -np.clip(axial, -6, 6) * np.sin(phase)]
        )
        change = 0.001 * np.einsum("ijk,ik->j", self.mapping, motion)
        return np.clip(self.grasp[7:] + change, *self.bounds.T)

    def act(self, tick: int, robot: np.ndarray, obj: np.ndarray) -> np.ndarray:
        # Preview five reference frames to account for the wrist servo response.
        j = min(tick // 10 + 5, len(self.rotation) - 1)
        frame = rot(robot[3:7]) * self.local.inv()
        delta = frame.inv().apply(obj[:3] - robot[:3]) + self.grasp[:3]
        self.drift += 0.085 * (1000 * delta - self.drift)
        actual = rot(obj[3:7])
        err = frame.inv().apply((self.rotation[j] * actual.inv()).as_rotvec())
        self.error += 0.22 * (err[1] - self.error)
        offset = np.cross([0, 1, 0], frame.inv().apply(-actual.as_matrix()[:, 1]))
        self.axis_error += 0.065 * (offset - self.axis_error)
        target = np.cross([0, 1, 0], self.frame.inv().apply(self.axis[j]))
        self.tilt += 0.045 * (0.82 * target - 0.62 * self.axis_error - self.tilt)
        desired = self.frame * Rot.from_rotvec(self.tilt)
        center = self.position[j] + 0.85 * (
            self.tips[j] - self.position[j] - desired.apply(self.local_tips)
        )
        wrist = center + desired.apply(self.grasp[:3]) + [0, 0, 0.002]
        return np.r_[wrist, quat(desired * self.local), self.fingers(tick)]
