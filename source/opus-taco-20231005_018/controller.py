"""Closed-loop tracking controller for the IK plan.

Per hand: the wrist pose target is the IK wrist trajectory with second-order servo feedforward (the bench's floating
pose servo is a spring-damper on a ~3.25 kg carriage, so a raw target lags ~0.1 s), plus a slow integral term that
removes steady sag (object weight).  During the grasp phase the IK finger posture is closed a bit further along the
flexion joints so the fingers squeeze the object; the wrist is optionally nudged towards the object's reference
motion (object-error feedback) while the object is held.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

FLEX_KEYS = ("MCP_FE", "PIP", "DIP", "IP", "CMC_FE")


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


class HandTrack:
    def __init__(self, side, plan, ref_t, servo, mass, inertia, params):
        self.side, self.p = side, params
        self.t = ref_t
        self.P, self.Q, self.F = plan[f"{side}_P"], plan[f"{side}_Q"], plan[f"{side}_F"]
        self.fnames = list(plan["finger_names_" + side])
        from scipy.ndimage import gaussian_filter1d
        from scipy.interpolate import CubicSpline
        sig = params["smooth_sigma"]
        P = gaussian_filter1d(self.P, sig, axis=0, mode="nearest") if sig > 0 else self.P.copy()
        Q = self.Q.copy()
        for i in range(1, len(Q)):
            if np.dot(Q[i], Q[i - 1]) < 0:
                Q[i] = -Q[i]
        if sig > 0:
            Q = gaussian_filter1d(Q, sig, axis=0, mode="nearest")
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
        self.rots = R.from_quat(Q, scalar_first=True)
        # rotation as rotvec relative to frame 0 (world), for spline derivatives
        rv = (self.rots * self.rots[0].inv()).as_rotvec()
        # start blend: desired motion starts at rest (robot starts with zero velocity)
        tau = params["start_tau"]
        sp_p = CubicSpline(self.t, P); sp_r = CubicSpline(self.t, rv)
        v0, w0 = sp_p(0, 1), sp_r(0, 1)
        c = (self.t * np.exp(-self.t / tau))[:, None] if tau > 0 else np.zeros((len(self.t), 1))
        P = P - c * v0
        rv = rv - c * w0
        self.Pd = P
        self.sp_p = CubicSpline(self.t, P); self.sp_r = CubicSpline(self.t, rv)
        self.rot0 = self.rots[0]
        self.servo, self.mass, self.inertia = servo, mass, inertia
        self.integ = np.zeros(3)
        self.integ_r = np.zeros(3)
        self.oi_p = np.zeros(3)
        self.oi_r = np.zeros(3)
        fb = params["obj_fb"].get(side)
        self.fb = fb
        if fb is not None:
            self.obj_ref = None   # set by set_object_reference
        flex = np.array([any(k in n for k in FLEX_KEYS) for n in self.fnames], float)
        self.flex = flex
        from scipy.ndimage import gaussian_filter1d as _g
        close = plan.get(f"{side}_close")
        self.close = _g(close, params["close_sigma"], axis=0, mode="nearest") if close is not None else None
        self.squeeze = np.array([params["squeeze_thumb"] if "thumb" in n else params["squeeze"] for n in self.fnames]) * flex

    def set_object_reference(self, t_ref, pos, quat):
        from scipy.spatial.transform import Slerp as _S
        self.obj_t, self.obj_p = t_ref, pos
        self.obj_slerp = _S(t_ref, R.from_quat(quat, scalar_first=True))

    def object_correction(self, t, obj_obs):
        """Wrist correction from the observed object pose error while the object is held (P + I)."""
        p = self.p
        name, t0, t1 = self.fb
        if obj_obs is None or not (t0 <= t <= t1):
            w = 0.0
        else:
            w = smoothstep((t - t0) / 0.2) * (1 - smoothstep((t - (t1 - 0.2)) / 0.2))
        if w == 0.0 or obj_obs is None:
            return None
        tt = np.clip(t, self.obj_t[0], self.obj_t[-1])
        pr = np.array([np.interp(tt, self.obj_t, self.obj_p[:, i]) for i in range(3)])
        rr = self.obj_slerp(tt)
        po = np.asarray(obj_obs[:3]); ro = R.from_quat(obj_obs[3:7], scalar_first=True)
        # gate: only correct while the object is actually in hand (object pose relative to the observed wrist close
        # to the planned relative pose); otherwise decay the integrators and leave the wrist on its plan
        if self.wrist_obs is not None:
            wp, wr = self.wrist_obs[:3], R.from_quat(self.wrist_obs[3:7], scalar_first=True)
            rel_obs = wr.inv().apply(po - wp)
            rel_plan = self.rots_at(tt).inv().apply(pr - self.sp_p(tt))
            if np.linalg.norm(rel_obs - rel_plan) > p["obj_gate_m"]:
                self.oi_p *= 0.95; self.oi_r *= 0.95
                return None
        ep = pr - po
        er = (rr * ro.inv()).as_rotvec()
        self.oi_p = np.clip(self.oi_p + p["obj_ki"] * ep * p["dt"] * w, -p["obj_imax"], p["obj_imax"])
        self.oi_r = np.clip(self.oi_r + p["obj_ki_r"] * er * p["dt"] * w, -p["obj_imax_r"], p["obj_imax_r"])
        cp = w * p["obj_kp"] * ep + self.oi_p
        cr = w * p["obj_kp_r"] * er + self.oi_r
        n = np.linalg.norm(cr)
        if n > p["obj_rmax"]:
            cr = cr * p["obj_rmax"] / n
        return po, cp, R.from_rotvec(cr)

    def rots_at(self, t):
        return R.from_rotvec(self.sp_r(t)) * self.rot0

    def interp(self, arr, t):
        return np.array([np.interp(t, self.t, arr[:, i]) for i in range(arr.shape[1])])

    def grasp_weight(self, t):
        g0, g1, r0, r1 = self.p["grasp"][self.side]
        return smoothstep((t - g0) / max(r0, 1e-6)) * (1 - smoothstep((t - g1) / max(r1, 1e-6)))

    def targets(self, t, wrist_obs=None, obj_corr=None, obj_obs=None):
        p = self.p
        self.wrist_obs = wrist_obs
        tl = min(t + p["lead_s"], self.t[-1])
        pos, vel, acc = self.sp_p(tl), self.sp_p(tl, 1), self.sp_p(tl, 2)
        rot = R.from_rotvec(self.sp_r(tl)) * self.rot0
        w, al = self.sp_r(tl, 1), self.sp_r(tl, 2)   # approx. (small-angle) world angular rate
        s = self.servo
        cmd_pos = pos + p["ff_v"] * s["kd_translation"] / s["kp_translation"] * vel \
            + p["ff_a"] * self.mass / s["kp_translation"] * acc
        rv = p["ff_v"] * s["kd_rotation"] / s["kp_rotation"] * w + p["ff_a"] * self.inertia / s["kp_rotation"] * al
        cmd_rot = R.from_rotvec(rv) * rot
        # integral correction on the observed wrist error (sag under load)
        if wrist_obs is not None and p["ki"] > 0:
            tb = max(t - p["obs_lag_s"], 0.0)
            ref_now_p = self.sp_p(tb)
            ref_now_r = R.from_rotvec(self.sp_r(tb)) * self.rot0
            e = ref_now_p - wrist_obs[:3]
            self.integ = np.clip(self.integ + p["ki"] * e * p["dt"], -p["imax"], p["imax"])
            er = (ref_now_r * R.from_quat(wrist_obs[3:], scalar_first=True).inv()).as_rotvec()
            self.integ_r = np.clip(self.integ_r + p["ki_r"] * er * p["dt"], -p["imax_r"], p["imax_r"])
        cmd_pos = cmd_pos + self.integ
        cmd_rot = R.from_rotvec(self.integ_r) * cmd_rot
        if self.fb is not None:
            c = self.object_correction(t, obj_obs)
            if c is not None:
                po, cp, Rc = c
                cmd_pos = po + Rc.apply(cmd_pos - po) + cp
                cmd_rot = Rc * cmd_rot
        q = self.interp(self.F, min(t + p["finger_lead_s"], self.t[-1]))
        q = q + self.grasp_weight(t) * self.squeeze
        lock = p["lock"].get(self.side)
        if lock is not None and self.close is not None:
            l0, l1, lr = lock
            if t > l0:
                ql = self.interp(self.F, l0) + p["squeeze_m"][self.side] * self.interp(self.close, l0)
                ql = ql + p["lock_extra_m"] * self.interp(self.close, l0)
                a = smoothstep((t - l0) / 0.05) * (1 - smoothstep((t - l1) / lr))
                qn = q + p["squeeze_m"][self.side] * self.interp(self.close, max(t, p["close_t"][self.side]))
                return cmd_pos, cmd_rot.as_quat(scalar_first=True), a * ql + (1 - a) * qn
        if self.close is not None:
            tc, ramp, open_m = p["close_t"][self.side], p["close_ramp"], p["open_m"][self.side]
            tq = min(t + p["finger_lead_s"], self.t[-1])
            if tq < tc:   # pre-grasp: fingers held open along the first grasp's closing direction
                dirv = self.interp(self.close, tc)
                q = q - open_m * dirv * smoothstep(tq / 0.1)
            else:
                a = smoothstep((tq - tc) / ramp)
                end = p["squeeze_end"].get(self.side)
                sq = p["squeeze_m"][self.side]
                if end is not None:
                    sq = sq * (1 - smoothstep((tq - end) / p["squeeze_end_ramp"]))
                q = q + ((1 - a) * -open_m + a * sq) * self.interp(self.close, max(tq, tc))
        return cmd_pos, cmd_rot.as_quat(scalar_first=True), q


DEFAULT_PARAMS = {
    "lead_s": 0.0, "smooth_sigma": 1.0, "start_tau": 0.08, "obs_lag_s": 0.0, "finger_lead_s": 0.05, "ff_v": 1.0, "ff_a": 1.0,
    "ki": 3.0, "imax": 0.05, "ki_r": 2.0, "imax_r": 0.3, "dt": 0.01,
    "squeeze": 0.0, "squeeze_thumb": 0.0, "close_sigma": 1.5,
    "squeeze_m": {"left": 0.01, "right": 0.01},
    "open_m": {"left": 0.0, "right": 0.0}, "close_t": {"left": 0.0, "right": 0.0}, "close_ramp": 0.1, "lock": {}, "lock_extra_m": 0.0,
    "obj_fb": {}, "obj_kp": 0.5, "obj_kp_r": 0.5, "obj_ki": 2.0, "obj_ki_r": 2.0, "obj_imax": 0.03,
    "obj_imax_r": 0.4, "obj_rmax": 0.6, "obj_gate_m": 0.04, "squeeze_end": {}, "squeeze_end_ramp": 0.3,
    # grasp window per hand: start time, end time, ramp-in, ramp-out (s)
    "grasp": {"left": (0.2, 3.5, 0.3, 0.3), "right": (0.25, 3.6, 0.3, 0.3)},
}
