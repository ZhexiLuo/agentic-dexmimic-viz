"""Time-indexed controller: feed-forward pose-servo inversion for the free wrists plus grip-biased finger targets.

The plan (30 Hz IK solution) is splined in time.  For each wrist the target pose is the reference pose shifted
by the servo's expected steady-state error so that the actual wrist follows the reference:
    p* = p_ref + (kd_t v_ref + M (a_ref) + F_load) / kp_t
    q* = q_ref * Exp((kd_r w_ref + I alpha_ref) / kp_r)        (body-frame angular terms)
An integral term on the observed wrist pose removes the residual (object load, DR gains).
Fingers of the grasping hand are closed by a per-joint bias while the object is held.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline

G = np.array([0.0, 0.0, -9.81])


def wxyz_to_xyzw(q):
    q = np.asarray(q)
    return np.concatenate([q[..., 1:], q[..., :1]], axis=-1)


def xyzw_to_wxyz(q):
    q = np.asarray(q)
    return np.concatenate([q[..., 3:], q[..., :3]], axis=-1)


def _continuous(q):
    q = np.asarray(q, float).copy()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return q


class HandTrack:
    def __init__(self, t, pos, quat, fingers, finger_names, ff_pos=None, ff_quat=None, ff_bc="clamped"):
        self.t0, self.t1 = t[0], t[-1]
        self.p = CubicSpline(t, pos, bc_type="clamped")
        self.r = RotationSpline(t, Rotation.from_quat(wxyz_to_xyzw(_continuous(quat))))
        self.fp = CubicSpline(t, pos if ff_pos is None else ff_pos, bc_type=ff_bc)
        self.fr = RotationSpline(t, Rotation.from_quat(wxyz_to_xyzw(_continuous(quat if ff_quat is None else ff_quat))))
        self.f = CubicSpline(t, fingers, bc_type="clamped")
        self.finger_names = list(finger_names)

    def at(self, t):
        t = float(np.clip(t, self.t0, self.t1))
        rot = self.r(t)
        w = self.fr(t, 1)      # body-frame angular rate (from the smoother feed-forward track)
        alpha = self.fr(t, 2)
        return (self.p(t), self.fp(t, 1), self.fp(t, 2), rot, w, alpha, self.f(t))


class Controller:
    def __init__(self, plan, joint_names, joint_units, servos, params):
        """plan: dict side -> dict(t, pos, quat, fingers, finger_names, mass, inertia, grip(t)->bias vector)."""
        self.names, self.units = list(joint_names), list(joint_units)
        self.servos = servos
        self.P = params
        self.tracks = {s: HandTrack(v["t"], v["pos"], v["quat"], v["fingers"], v["finger_names"],
                                  v.get("ff_pos"), v.get("ff_quat"), params.get("ff_bc", "clamped"))
                       for s, v in plan.items()}
        self.plan = plan
        self.cols = {}
        c = 0
        for n, u in zip(self.names, self.units):
            w = 7 if u == "pose_wxyz" else 1
            self.cols[n] = slice(c, c + w)
            c += w
        self.integ = {}
        self.fb = {}
        self.last_t = None

    def _object_correction(self, side, t, frame):
        """Wrist pose change that would bring the held object to its reference, keeping the in-hand transform.

        Uses the observed wrist (robot_q) and object root (bodies) poses; returns a low-passed, gain-scaled and
        clipped (dp, rotvec) in the world frame, faded with the hold schedule."""
        P, pl = self.P, self.plan[side]
        fb = P.get("obj_fb")
        state = self.fb.setdefault(side, {"dp": np.zeros(3), "dr": np.zeros(3)})
        body = pl.get("object_body")
        hold = pl["hold"](t)
        if not fb or body is None or body not in frame.get("bodies", {}) or t < fb.get("t_start", 0.0):
            target_dp, target_dr = np.zeros(3), np.zeros(3)
        else:
            q = np.asarray(frame["robot_q"], float)[self.cols[f"{side}_wrist_joint"]]
            pw, Rw = q[:3], Rotation.from_quat(wxyz_to_xyzw(q[3:7]))
            ob = np.asarray(frame["bodies"][body], float)
            po, Ro = ob[:3], Rotation.from_quat(wxyz_to_xyzw(ob[3:7]))
            p_rel = Rw.inv().apply(po - pw)
            R_rel = Rw.inv() * Ro
            tr = t - fb.get("obs_lag_s", 0.0)
            po_ref, Ro_ref = pl["obj_pos"](tr), pl["obj_rot"](tr)
            Rw_star = Ro_ref * R_rel.inv()
            pw_star = po_ref - Rw_star.apply(p_rel)
            dr = (Rw_star * Rw.inv()).as_rotvec()
            dp = pw_star - pw
            target_dp = fb.get("gain_p", 0.5) * dp * hold
            target_dr = fb.get("gain_r", 0.5) * dr * hold
        # accumulate (integral-like) or proportional
        a = fb.get("alpha", 0.2) if fb else 1.0
        if fb and fb.get("integral", False):
            state["dp"] = state["dp"] + a * target_dp
            state["dr"] = state["dr"] + a * target_dr
            if hold <= 0:
                state["dp"] *= (1 - a); state["dr"] *= (1 - a)
        else:
            state["dp"] = (1 - a) * state["dp"] + a * target_dp
            state["dr"] = (1 - a) * state["dr"] + a * target_dr
        if fb:
            lp, lr = fb.get("max_p", 0.02), np.radians(fb.get("max_r_deg", 10.0))
            n = np.linalg.norm(state["dp"])
            if n > lp:
                state["dp"] *= lp / n
            n = np.linalg.norm(state["dr"])
            if n > lr:
                state["dr"] *= lr / n
        return state["dp"], state["dr"]

    def _wrist_target(self, side, t, obs=None, corr=None):
        P, s = self.P, self.servos[f"{side}_wrist_joint"]
        p, v, a, rot, w, alpha, _ = self.tracks[side].at(t + P.get("lead_s", 0.0))
        zb = P.get("z_bump", {}).get(side)
        if zb:
            # smooth raised-cosine lift of the wrist target between t0 and t1 (avoid jamming the object on the table)
            t0, t1, dz = zb
            if t0 < t < t1:
                p = p + np.array([0.0, 0.0, dz * 0.5 * (1 - np.cos(2 * np.pi * (t - t0) / (t1 - t0)))])
        if corr is not None:
            p = p + corr[0]
            rot = Rotation.from_rotvec(corr[1]) * rot
        pl = self.plan[side]
        M = pl["mass"]
        load = np.zeros(3)
        hold = pl["hold"](t)
        if hold > 0:
            load = hold * pl["object_mass"] * (a - G) * P.get("load_gain", 1.0)
        F = P.get("kd_gain", 1.0) * s["kd_translation"] * v + M * a + load
        pt = p + F / s["kp_translation"]
        # Rotation: body-frame rate terms.
        Rm = rot.as_matrix()
        wb, ab = w, alpha  # scipy RotationSpline derivatives are body-frame rates
        I = pl["inertia"]
        tau = P.get("kd_gain", 1.0) * s["kd_rotation"] * wb + I * ab
        if hold > 0:
            # torque from object weight about the wrist (object COM offset in wrist frame)
            r_c = pl["object_com_in_wrist"](t)
            tau = tau + hold * P.get("load_gain", 1.0) * np.cross(r_c, Rm.T @ (pl["object_mass"] * (a - G)))
        qt = rot * Rotation.from_rotvec(tau / s["kp_rotation"])
        if obs is not None and P.get("ki", 0.0) > 0:
            ip = self.integ.setdefault(side, np.zeros(3))
            pt = pt + ip
        return np.concatenate([pt, xyzw_to_wxyz(qt.as_quat())])

    def initial(self):
        out = {}
        for side, tr in self.tracks.items():
            p, _, _, rot, _, _, f = tr.at(0.0)
            out[f"{side}_wrist_joint"] = list(np.concatenate([p, xyzw_to_wxyz(rot.as_quat())]))
            for n, x in zip(tr.finger_names, f):
                out[n] = float(x)
        return out

    def targets(self, frame):
        t = float(frame["time_s"])
        q = np.asarray(frame["robot_q"], float)
        out = {}
        for side, tr in self.tracks.items():
            name = f"{side}_wrist_joint"
            if self.P.get("ki", 0.0) > 0 and self.last_t is not None:
                dt = t - self.last_t
                p_obs = q[self.cols[name]][:3]
                p_ref = tr.at(t - self.P.get("obs_lag_s", 0.0))[0]
                ip = self.integ.setdefault(side, np.zeros(3))
                ip += self.P["ki"] * (p_ref - p_obs) * dt
                lim = self.P.get("i_lim", 0.03)
                np.clip(ip, -lim, lim, out=ip)
            corr = self._object_correction(side, t, frame) if self.P.get("obj_fb") else None
            kc = self.P.get("wrist_fb", 0.0)
            if kc > 0:
                qw = q[self.cols[name]]
                lag = self.P.get("obs_lag_s", 0.016)
                p_ref, _, _, r_ref = tr.at(max(t - lag, 0.0))[:4]
                dp = kc * (p_ref - qw[:3])
                dr = self.P.get("wrist_fb_rot", kc) * (r_ref * Rotation.from_quat(wxyz_to_xyzw(qw[3:7])).inv()).as_rotvec()
                lim = self.P.get("wrist_fb_max", 0.02)
                n = np.linalg.norm(dp)
                if n > lim:
                    dp *= lim / n
                if corr is None:
                    corr = (dp, dr)
                else:
                    corr = (corr[0] + dp, corr[1] + dr)
            out[name] = [float(x) for x in self._wrist_target(side, t, obs=q, corr=corr)]
            f_plan = tr.at(t + self.P.get("finger_lead_s", 0.0))[6]
            bias = self.plan[side]["grip"](t)
            ag = self.P.get("adaptive_grip")
            if ag:
                # Full bias only while the finger is blocked (by the object) near its planned angle; a finger
                # that closes freely gets its bias reduced, limiting the fingertip deviation it causes.
                q_f = np.array([q[self.cols[n]][0] for n in tr.finger_names])
                dev = q_f - tr.at(t)[6]
                d0, d1 = ag.get("d0", 0.04), ag.get("d1", 0.08)
                s = np.clip((d1 - dev) / (d1 - d0), 0.0, 1.0)
                pos = bias > 0
                bias = np.where(pos, np.minimum(bias, d0 + (bias - d0) * s), bias)
            f = f_plan + bias
            lo, hi = self.plan[side]["finger_lo"], self.plan[side]["finger_hi"]
            f = np.clip(f, lo, hi)
            for n, x in zip(tr.finger_names, f):
                out[n] = float(x)
        self.last_t = t
        return out
