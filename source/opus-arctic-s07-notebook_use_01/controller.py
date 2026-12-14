"""Closed-loop controller around the offline plan.

Wrist: inverse servo-dynamics feed-forward (plan.WristPlan) + integral action on the observed wrist position, which
absorbs the held object's weight and contact forces. Fingers: cubic-spline IK targets plus a time-gated extra
flexion ("squeeze") of the grasping hand while the reference holds the object.
"""
import numpy as np

from scipy.spatial.transform import Rotation as R

from plan import WristPlan, FingerPlan

DEFAULTS = dict(
    squeeze={"left": 0.2, "right": 0.0},          # extra flexion [rad] on flexion joints while grasping
    squeeze_thumb={"left": 0.2, "right": 0.0},
    grasp_window_s=(38 / 30, 650 / 30),            # reference frames 38..650: the left hand holds the notebook
    ramp_s=8 / 30,
    press_n={"left": 0.0, "right": 0.0},         # wrist pressing force toward the object [N]
    press_window_s={"left": (0.0, 1e9), "right": (0.0, 1e9)},
    press_up_n={"left": 0.0, "right": 0.0},       # world +z support force while near the object [N]
    obj_gain=0.0,                                  # fraction of the object pose error corrected through the wrists
    obj_max_shift_m=0.03,                          # cap of the resulting wrist displacement
    obj_window_s=(40 / 30, 650 / 30),
    obj_filter=0.3,                                # first-order filter coefficient per control step
    beta_t=0.0,                                    # extra proportional feedback on observed wrist position (x kp)
    beta_r=0.0,                                    # extra proportional feedback on observed wrist rotation (x kp_r)
    ki_r=0.0,                                      # rotational integral gain [N m/(rad s)]
    integral_limit_nm=3.0,
    wrist_offset={"left": [0.0, 0.0, 0.0], "right": [0.0, 0.0, 0.0]},   # in the wrist frame, during grasp window
    ki=400.0,                                      # wrist integral gain [N/(m s)]
    integral_limit_n=15.0,
)
FLEX_KEYS = ("MCP_FE", "PIP", "DIP", "CMC_FE", "_IP")


class Controller:
    def __init__(self, plan, servos, sides, finger_bounds, params=None):
        self.p = dict(DEFAULTS, **(params or {}))
        self.sides = sides
        self.plan = plan
        t = plan["time_s"]
        self.t_end = float(t[-1])
        self.wrist = {s: WristPlan(t, plan[f"{s}_wrist"], servos[s]) for s in sides}
        self.fingers = {s: FingerPlan(t, plan[f"{s}_fingers"]) for s in sides}
        self.names = {s: [str(n) for n in plan[f"{s}_finger_names"]] for s in sides}
        self.flex = {s: np.array([any(k in n for k in FLEX_KEYS) for n in self.names[s]], float) for s in sides}
        self.thumb = {s: np.array(["thumb" in n for n in self.names[s]], float) for s in sides}
        self.bounds = finger_bounds
        self.servos = servos
        self.integral = {s: np.zeros(3) for s in sides}
        self.integral_r = {s: np.zeros(3) for s in sides}
        self.obj_err = None   # filtered (rotvec, translation of centre) correction
        self.last_t = None

    def gate(self, ts):
        a, b = self.p["grasp_window_s"]
        r = self.p["ramp_s"]
        return float(np.clip((ts - a) / r, 0, 1) * np.clip((b - ts) / r, 0, 1))

    def press(self, s, ts):
        a, b = self.p["press_window_s"][s]
        if not (a <= ts <= b) or f"{s}_press_w" not in self.plan:
            return np.zeros(3)
        f = ts * 30.0
        i = int(np.clip(np.floor(f), 0, len(self.plan["time_s"]) - 2))
        u = f - i
        w = (1 - u) * self.plan[f"{s}_press_w"][i] + u * self.plan[f"{s}_press_w"][i + 1]
        d = (1 - u) * self.plan[f"{s}_press_dir"][i] + u * self.plan[f"{s}_press_dir"][i + 1]
        return (self.p["press_n"][s] * w * d / (np.linalg.norm(d) + 1e-9)
                + self.p["press_up_n"][s] * w * np.array([0.0, 0.0, 1.0]))

    def reference_pose(self, side, ts):
        _, p, r = self.wrist[side].target(min(ts, self.t_end))
        q = r.as_quat()
        return np.concatenate([p, [q[3], q[0], q[1], q[2]]])

    def initial(self, side):
        lo, hi = self.bounds[side]
        return self.reference_pose(side, 0.0), np.clip(self.fingers[side](0.0), lo, hi)

    def object_reference(self, ts):
        f = np.clip(ts * 30.0, 0, len(self.plan["time_s"]) - 1.000001)
        i = int(np.floor(f)); u = f - i
        p = (1 - u) * self.plan["obj_pos"][i] + u * self.plan["obj_pos"][i + 1]
        r0 = R.from_quat(self.plan["obj_quat"][i][[1, 2, 3, 0]])
        r1 = R.from_quat(self.plan["obj_quat"][i + 1][[1, 2, 3, 0]])
        return p, r0 * R.from_rotvec((r0.inv() * r1).as_rotvec() * u)

    def object_correction(self, ts, obj_obs):
        """Rigid world transform (rotation about the observed centre, translation) moving obs -> reference."""
        a, b = self.p["obj_window_s"]
        if obj_obs is None or self.p["obj_gain"] <= 0 or not (a <= ts <= b):
            self.obj_err = None
            return None
        p_ref, r_ref = self.object_reference(ts)
        p_obs, r_obs = obj_obs
        c_local = self.plan["obj_center_local"]
        c_ref, c_obs = r_ref.apply(c_local) + p_ref, r_obs.apply(c_local) + p_obs
        rv = (r_ref * r_obs.inv()).as_rotvec()
        err = np.concatenate([rv, c_ref - c_obs, c_obs])
        k = self.p["obj_filter"]
        self.obj_err = err if self.obj_err is None else (1 - k) * self.obj_err + k * err
        return self.obj_err

    def apply_correction(self, cmd, corr):
        g = self.p["obj_gain"] * self.gate_obj
        rv, dt_, c = corr[:3], corr[3:6], corr[6:]
        for _ in range(2):
            rot = R.from_rotvec(g * rv)
            p_new = rot.apply(cmd[:3] - c) + c + g * dt_
            shift = np.linalg.norm(p_new - cmd[:3])
            if shift <= self.p["obj_max_shift_m"] or g == 0:
                break
            g *= self.p["obj_max_shift_m"] / shift
        r_new = rot * R.from_quat(cmd[[4, 5, 6, 3]])
        q = r_new.as_quat()
        return np.concatenate([p_new, [q[3], q[0], q[1], q[2]]])

    def wrist_feedback(self, s, cmd, ts, dt, pose_obs):
        """Raise the effective servo stiffness: cmd += beta (ref - obs) (position and body-frame rotation), plus a
        rotational integral."""
        if pose_obs is None:
            return cmd
        _, p_ref, r_ref = self.wrist[s].target(ts)
        p_obs, r_obs = pose_obs
        cmd = cmd.copy()
        cmd[:3] = cmd[:3] + self.p["beta_t"] * (p_ref - p_obs)
        e = (r_obs.inv() * r_ref).as_rotvec()          # body frame error
        if self.p["ki_r"] > 0:
            self.integral_r[s] = np.clip(self.integral_r[s] + self.p["ki_r"] * e * dt,
                                         -self.p["integral_limit_nm"], self.p["integral_limit_nm"])
        extra = self.p["beta_r"] * e + self.integral_r[s] / self.servos[s]["kp_rotation"]
        r_cmd = R.from_quat(cmd[[4, 5, 6, 3]]) * R.from_rotvec(extra)
        q = r_cmd.as_quat()
        cmd[3:] = [q[3], q[0], q[1], q[2]]
        return cmd

    def step(self, ts, wrist_obs=None, obj_obs=None, wrist_pose_obs=None):
        """Targets for time ts. wrist_obs: side -> observed wrist position (3,) or None;
        obj_obs: (position (3,), scipy Rotation) of the bottom part or None."""
        ts = min(ts, self.t_end)
        dt = 0.0 if self.last_t is None else max(0.0, ts - self.last_t)
        self.last_t = ts
        g = self.gate(ts)
        a, b = self.p["obj_window_s"]
        r = self.p["ramp_s"]
        self.gate_obj = float(np.clip((ts - a) / r, 0, 1) * np.clip((b - ts) / r, 0, 1))
        corr = self.object_correction(ts, obj_obs)
        out = {}
        for s in self.sides:
            _, p_ref, _ = self.wrist[s].target(ts)
            if wrist_obs is not None and s in wrist_obs and self.p["ki"] > 0:
                self.integral[s] += self.p["ki"] * (p_ref - wrist_obs[s]) * dt
                lim = self.p["integral_limit_n"]
                self.integral[s] = np.clip(self.integral[s], -lim, lim)
            extra = self.integral[s] + self.press(s, ts)
            cmd, _, _ = self.wrist[s].target(ts, extra)
            off = np.asarray(self.p["wrist_offset"][s], float)
            if g > 0 and np.any(off):
                cmd = cmd.copy()
                cmd[:3] += g * R.from_quat(cmd[[4, 5, 6, 3]]).apply(off)
            if wrist_pose_obs is not None:
                cmd = self.wrist_feedback(s, cmd, ts, dt, wrist_pose_obs.get(s))
            if corr is not None:
                cmd = self.apply_correction(cmd, corr)
            q = self.fingers[s](ts)
            q = q + g * (self.p["squeeze"][s] * self.flex[s] * (1 - self.thumb[s])
                         + self.p["squeeze_thumb"][s] * self.flex[s] * self.thumb[s])
            lo, hi = self.bounds[s]
            out[s] = (cmd, np.clip(q, lo, hi))
        return out
