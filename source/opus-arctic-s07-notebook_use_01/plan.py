"""Plan construction: smooth the 30 Hz IK solution and add the inverse servo-dynamics feed-forward.

The wrist pose servo is F = kp (x* - x) - kd v (world, translation) and tau = kp_r Log(q^-1 q*) - kd_r w (body).
To follow x_ref(t) with the known carriage+hand inertia M, command x* = x_ref + (M a_ref + kd v_ref + F_ext) / kp.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as R

MASS_T = 3.25      # carriage (2 kg) + hand, translation effective mass [kg]
INERTIA_R = 0.21   # rotational effective inertia about the wrist [kg m^2]


def _wxyz_to_R(q):
    return R.from_quat(np.asarray(q)[..., [1, 2, 3, 0]])


def _R_to_wxyz(r):
    q = r.as_quat()
    return q[..., [3, 0, 1, 2]]


class WristPlan:
    def __init__(self, t, wrist7, servo, ff_scale=1.0):
        self.servo = servo
        pos = wrist7[:, :3]
        q = wrist7[:, 3:].copy()
        for i in range(1, len(q)):          # continuous quaternion sign
            if np.dot(q[i], q[i - 1]) < 0:
                q[i] = -q[i]
        self.pos = CubicSpline(t, pos, bc_type="clamped")
        rots = _wxyz_to_R(q)
        # rotation as rotvec relative to the first orientation, unwrapped by integration of increments
        rel = [np.zeros(3)]
        for i in range(1, len(q)):
            rel.append(rel[-1] + (rots[i - 1].inv() * rots[i]).as_rotvec())
        # body-frame cumulative increments: good enough for smooth velocity/acceleration estimates
        self.rot_inc = CubicSpline(t, np.array(rel), bc_type="clamped")
        self.t, self.rots = t, rots
        self.ff_scale = ff_scale

    def reference(self, ts):
        p = self.pos(ts)
        i = np.clip(np.searchsorted(self.t, ts) - 1, 0, len(self.t) - 2)
        a = (ts - self.t[i]) / (self.t[i + 1] - self.t[i])
        r0, r1 = self.rots[i], self.rots[i + 1]
        r = r0 * R.from_rotvec((r0.inv() * r1).as_rotvec() * a)
        return p, r

    def target(self, ts, extra_force=np.zeros(3)):
        """Commanded pose [x, y, z, qw, qx, qy, qz] for time ts (feed-forward included)."""
        s = self.servo
        p, r = self.reference(ts)
        v, acc = self.pos(ts, 1), self.pos(ts, 2)
        w, al = self.rot_inc(ts, 1), self.rot_inc(ts, 2)   # body-frame angular velocity / acceleration
        k = self.ff_scale
        p_cmd = p + k * (MASS_T * acc + s["kd_translation"] * v) / s["kp_translation"] + extra_force / s["kp_translation"]
        off = k * (INERTIA_R * al + s["kd_rotation"] * w) / s["kp_rotation"]
        r_cmd = r * R.from_rotvec(off)
        return np.concatenate([p_cmd, _R_to_wxyz(r_cmd)]), p, r


class FingerPlan:
    def __init__(self, t, q):
        self.spline = CubicSpline(t, q, bc_type="clamped")

    def __call__(self, ts):
        return self.spline(ts)
