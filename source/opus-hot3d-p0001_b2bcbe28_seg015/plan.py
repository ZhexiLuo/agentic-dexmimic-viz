"""Time-indexed plan of wrist poses and finger joints, with servo feedforward.

The plan stores per-reference-frame (30 Hz) wrist positions, wrist quaternions and finger joints for both hands.
`targets(t)` interpolates them and adds the inverse of the pose servo's dynamics (force = kp (x* - x) - kd v):
x* = x + (kd v + M a) / kp, and the analogous rotational term, so the wrist follows the plan without lag.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from retarget import FINGER_NAMES

SIDES = ("left", "right")


class Plan:
    def __init__(self, time_s, wrist_pos, wrist_quat, fingers, servos, masses, inertias, lead_s=0.0):
        """wrist_pos[side] (T,3), wrist_quat[side] (T,4) wxyz, fingers[side] (T,22)."""
        self.t0, self.t1 = float(time_s[0]), float(time_s[-1])
        self.lead = lead_s
        self.pos, self.rot, self.fing, self.ff = {}, {}, {}, {}
        for s in SIDES:
            self.pos[s] = CubicSpline(time_s, wrist_pos[s], bc_type="natural")
            q = np.array(wrist_quat[s], float)
            for i in range(1, len(q)):
                if np.dot(q[i], q[i - 1]) < 0:
                    q[i] = -q[i]
            # Rotation as a smooth rotation vector relative to the first frame (continuous, small steps).
            r0 = Rotation.from_quat(q[0], scalar_first=True)
            rel = (r0.inv() * Rotation.from_quat(q, scalar_first=True)).as_rotvec()
            for i in range(1, len(rel)):  # unwrap
                a, b = rel[i - 1], rel[i]
                n = np.linalg.norm(b)
                if n > 1e-9:
                    alt = b - 2 * np.pi * b / n
                    if np.linalg.norm(alt - a) < np.linalg.norm(b - a):
                        rel[i] = alt
            self.rot[s] = (r0, CubicSpline(time_s, rel, bc_type="natural"))
            self.fing[s] = CubicSpline(time_s, fingers[s], bc_type="natural")
            sv = servos[f"{s}_wrist_joint"]
            self.ff[s] = dict(kp_t=sv["kp_translation"], kd_t=sv["kd_translation"], kp_r=sv["kp_rotation"],
                              kd_r=sv["kd_rotation"], m=masses[s], I=inertias[s])

    def _clamp(self, t):
        return min(max(t, self.t0), self.t1)

    def wrist(self, s, t, feedforward=True):
        tc = self._clamp(t)
        p = self.pos[s](tc)
        r0, spl = self.rot[s]
        rv = spl(tc)
        R = r0 * Rotation.from_rotvec(rv)
        if not feedforward or t < self.t0 or t > self.t1:
            return p, R
        ff = self.ff[s]
        v, a = self.pos[s](tc, 1), self.pos[s](tc, 2)
        p_cmd = p + (ff["kd_t"] * v + ff["m"] * a) / ff["kp_t"]
        # angular velocity in body frame from finite differences of the rotation
        h = 1e-3
        Rm = r0 * Rotation.from_rotvec(spl(self._clamp(tc - h)))
        Rp = r0 * Rotation.from_rotvec(spl(self._clamp(tc + h)))
        wb_m = (Rm.inv() * R).as_rotvec() / h
        wb_p = (R.inv() * Rp).as_rotvec() / h
        w = 0.5 * (wb_m + wb_p)
        alpha = (wb_p - wb_m) / h
        tau = ff["kd_r"] * w + ff["I"] * alpha
        R_cmd = R * Rotation.from_rotvec(tau / ff["kp_r"])
        return p_cmd, R_cmd

    def fingers(self, s, t):
        return self.fing[s](self._clamp(t))

    def targets(self, t, extra_offsets=None):
        out = {}
        for s in SIDES:
            p, R = self.wrist(s, t + self.lead)
            if extra_offsets and s in extra_offsets:
                p = p + extra_offsets[s]
            q = R.as_quat(scalar_first=True)
            out[f"{s}_wrist_joint"] = [float(x) for x in p] + [float(x) for x in q / np.linalg.norm(q)]
            f = self.fingers(s, t + self.lead)
            for n, v in zip(FINGER_NAMES, f):
                out[f"{s}_{n}"] = float(v)
        return out
