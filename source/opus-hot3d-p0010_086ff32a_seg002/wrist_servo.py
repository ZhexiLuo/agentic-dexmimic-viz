"""Wrist pose-servo feedforward and closed-loop correction for the vw_free virtual wrist.

The bench servo is F = kp_t (x* - x) - kd_t v, tau_body = kp_r log(q^-1 q*) - kd_r w_body on the wrist carriage
(gravity compensated). To track a reference x_r(t) we invert it: x* = x_r + (kd_t v_r + M a_r)/kp_t, and for the
rotation q* = q_r exp((kd_r w_r + I dw_r)/kp_r), plus a proportional correction on the observed tracking error.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as R


class WristTrajectory:
    def __init__(self, times, wrist7, sigma=0.0):
        from scipy.ndimage import gaussian_filter1d
        self.t = np.asarray(times, float)
        pos = np.asarray(wrist7[:, :3], float)
        if sigma > 0:
            pos = gaussian_filter1d(pos, sigma, axis=0, mode="nearest")
        rots = R.from_quat(wrist7[:, 3:], scalar_first=True)
        # unwrap rotations into a continuous rotation vector relative to the first frame for spline fitting
        self.pos = CubicSpline(self.t, pos)
        self.r0 = rots[0]
        rel = (self.r0.inv() * rots).as_quat()
        for i in range(1, len(rel)):
            if np.dot(rel[i], rel[i - 1]) < 0:
                rel[i] = -rel[i]
        if sigma > 0:
            rel = gaussian_filter1d(rel, sigma, axis=0, mode="nearest")
            rel /= np.linalg.norm(rel, axis=1, keepdims=True)
        self.quat = CubicSpline(self.t, rel)  # normalized on evaluation

    def rot(self, t):
        t = np.clip(t, self.t[0], self.t[-1])
        return self.r0 * R.from_quat(self.quat(t))

    def state(self, t, h=1e-3):
        """Position, velocity, acceleration (world) and rotation, body angular vel/acc."""
        tc = np.clip(t, self.t[0], self.t[-1])
        p = self.pos(tc); v = self.pos(tc, 1); a = self.pos(tc, 2)
        if t >= self.t[-1] or t <= self.t[0]:
            v = v * 0; a = a * 0
        r = self.rot(tc)
        rp = self.rot(tc + h); rm = self.rot(tc - h)
        wb_p = (r.inv() * rp).as_rotvec() / h
        wb_m = (rm.inv() * r).as_rotvec() / h
        wb = 0.5 * (wb_p + wb_m)
        ab = (wb_p - wb_m) / h
        if t >= self.t[-1] or t <= self.t[0]:
            wb = wb * 0; ab = ab * 0
        return p, v, a, r, wb, ab


def servo_target(traj, t, gains, mass, inertia, obs=None, kc_t=0.0, kc_r=0.0, lead=0.0, shift=None, ff_acc=1.0):
    p, v, a, r, wb, ab = traj.state(t + lead)
    if shift is not None:
        p = p + shift
    xt = p + (gains["kd_translation"] * v + ff_acc * mass * a) / gains["kp_translation"]
    off = (gains["kd_rotation"] * wb + ff_acc * inertia * ab) / gains["kp_rotation"]
    if obs is not None:
        x_obs, r_obs = obs
        xt = xt + kc_t * (p - x_obs)
        off = off + kc_r * (r_obs.inv() * r).as_rotvec()
    rt = r * R.from_rotvec(off)
    q = rt.as_quat(scalar_first=True)
    return np.concatenate([xt, q / np.linalg.norm(q)])
