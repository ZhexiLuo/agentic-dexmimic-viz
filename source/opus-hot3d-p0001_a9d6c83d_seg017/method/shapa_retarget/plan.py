"""Time-continuous plan built from the per-frame IK solution, with servo feedforward.

The free wrist is driven by a spring-damper pose servo (kp, kd per hand). For a reference trajectory x(t), the
command u = x + (kd * v + m * a) / kp makes the servo track x without lag (m = kd^2 / (4 kp), the critically damped
effective mass). The same is done for orientation with the rotational gains. A closed-loop integral term on the
observed wrist error removes steady offsets (object load, DR gain changes).
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as R, RotationSpline


class HandPlan:
    def __init__(self, time_s, pos, quat, fingers, servo, finger_offset=None, finger_names=None):
        self.t = np.asarray(time_s)
        self.pos = CubicSpline(self.t, pos, axis=0)
        self.rot = RotationSpline(self.t, R.from_quat(quat, scalar_first=True))
        f = np.asarray(fingers, float)
        if finger_offset is not None:
            f = f + finger_offset
        self.fing = CubicSpline(self.t, f, axis=0)
        self.finger_names = list(finger_names) if finger_names is not None else []
        self.kp, self.kd = servo["kp_translation"], servo["kd_translation"]
        self.kpr, self.kdr = servo["kp_rotation"], servo["kd_rotation"]
        self.m = self.kd ** 2 / (4 * self.kp)
        self.I = self.kdr ** 2 / (4 * self.kpr)

    def reference(self, t):
        t = float(np.clip(t, self.t[0], self.t[-1]))
        return self.pos(t), self.rot(t), self.fing(t)

    def command(self, t, ff=1.0, lead=0.0):
        """Wrist pose command [x,y,z,qw,qx,qy,qz] and finger targets at time t."""
        tc = float(np.clip(t + lead, self.t[0], self.t[-1]))
        x = self.pos(tc)
        v = self.pos(tc, 1)
        a = self.pos(tc, 2)
        u = x + ff * (self.kd * v + self.m * a) / self.kp
        rot = self.rot(tc)
        h = 1e-3
        def omega(tt):  # world-frame angular velocity by central difference
            a0, a1 = float(np.clip(tt - h, self.t[0], self.t[-1])), float(np.clip(tt + h, self.t[0], self.t[-1]))
            if a1 <= a0:
                return np.zeros(3)
            return (self.rot(a1) * self.rot(a0).inv()).as_rotvec() / (a1 - a0)
        w = omega(tc)
        al = (omega(tc + 0.01) - omega(tc - 0.01)) / 0.02
        corr = ff * (self.kdr * w + self.I * al) / self.kpr
        q = (R.from_rotvec(corr) * rot).as_quat(scalar_first=True)
        return u, q, self.fing(float(np.clip(t, self.t[0], self.t[-1])))
