"""Online controller: interpolates the plan, adds wrist-servo feed-forward and closed-loop object correction."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R, Slerp

FLEX_KEYS = ("_FE", "_PIP", "_DIP", "_IP")
DEFAULTS = {"squeeze": 0.15, "ff": 1.0, "lead_s": 0.0, "smooth_sigma": 1.5, "finger_sigma": 1.0,
            "control_dt_ticks": 3, "contact_w": 3.0,
            "ki_p": 0.0, "ki_r": 0.0, "kp_p": 0.0, "kp_r": 0.0, "leak": 0.0, "obs_delay_s": 0.0, "give_up_m": 0.15,
            "max_off_m": 0.025, "max_off_rad": 0.35, "park_offset": [0.0, 0.45, 0.25]}


def make_controller(task, plan, cfg):
    import mujoco
    side = task.hand_sides[0]
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    carriage = model.body(f"{side}_wrist_carriage").id
    mass = float(model.body_subtreemass[carriage])
    inertia = float(np.mean(model.body_inertia[carriage])) + 0.002
    servo = task.robot.semantics["pose_servos"][f"{side}_wrist_joint"]
    return Controller(task, plan, cfg, mass, inertia, servo)


class Controller:
    def __init__(self, task, plan, cfg, mass, inertia, servo):
        self.cfg, self.plan, self.side = cfg, plan, task.hand_sides[0]
        t = plan["time_s"]
        self.t = t
        sig = cfg["smooth_sigma"]
        pos = gaussian_filter1d(plan["wrist_pos"], sig, axis=0, mode="nearest") if sig > 0 else plan["wrist_pos"]
        rot = R.from_quat(plan["wrist_quat"], scalar_first=True)
        if sig > 0:  # smooth rotation via rotvec relative to frame-wise mean anchor
            rv = (rot[0].inv() * rot).as_rotvec()
            rv = np.unwrap(rv, axis=0) if False else rv
            rot = rot[0] * R.from_rotvec(gaussian_filter1d(rv, sig, axis=0, mode="nearest"))
        self.pos, self.rot = pos, rot
        dt = np.gradient(t)
        self.vel = np.gradient(pos, axis=0) / dt[:, None]
        self.acc = np.gradient(self.vel, axis=0) / dt[:, None]
        # world angular velocity
        quats = rot.as_quat()
        w = np.zeros((len(t), 3))
        for i in range(len(t) - 1):
            w[i] = (rot[i + 1] * rot[i].inv()).as_rotvec() / (t[i + 1] - t[i])
        w[-1] = w[-2]
        w = 0.5 * (w + np.vstack([w[:1], w[:-1]]))
        self.omega = w
        self.alpha = np.gradient(w, axis=0) / dt[:, None]
        self.slerp = Slerp(t, rot)
        fingers = plan["fingers"].copy()
        if cfg["finger_sigma"] > 0:
            fingers = gaussian_filter1d(fingers, cfg["finger_sigma"], axis=0, mode="nearest")
        names = plan["finger_names"]
        flex = np.array([any(k in n for k in FLEX_KEYS) and "thumb_CMC" not in n for n in names])
        fingers = fingers + cfg["squeeze"] * flex[None]
        self.fingers = np.clip(fingers, plan["finger_lo"], plan["finger_hi"])
        self.finger_names = names
        self.mass, self.inertia, self.servo = mass, inertia, servo
        self.obj_pos = plan["obj_pos"]
        self.obj_slerp = Slerp(t, R.from_quat(plan["obj_quat"], scalar_first=True))
        self.off = {}  # episode -> [offset translation (3), offset rotvec (3)]
        n = len(t)
        # Optimised feed-forward corrections (from optimize.py): wrist offset about the object, finger deltas.
        self.plan_off = np.asarray(plan.get("wrist_off", np.zeros((n, 6))), float)
        self.finger_delta = np.asarray(plan.get("finger_delta", np.zeros((n, len(names)))), float)

    def object_ref(self, ts):
        ts = float(np.clip(ts, self.t[0], self.t[-1]))
        p = np.array([np.interp(ts, self.t, self.obj_pos[:, k]) for k in range(3)])
        return p, self.obj_slerp([ts])[0]

    def update_offset(self, ep, ts, obj_q, dt):
        """Integral correction of the wrist so the grasped object follows its reference pose."""
        c = self.cfg
        off = self.off.setdefault(ep, np.zeros(6))
        if obj_q is None or c["ki_p"] == 0 and c["ki_r"] == 0:
            return off
        p_obs = np.asarray(obj_q[:3], float)
        r_obs = R.from_quat(np.asarray(obj_q[3:7], float), scalar_first=True)
        p_ref, r_ref = self.object_ref(ts - c["obs_delay_s"])
        e_p = p_ref - p_obs
        e_r = (r_ref * r_obs.inv()).as_rotvec()
        if np.linalg.norm(e_p) > c["give_up_m"]:
            return off
        off[:3] += c["ki_p"] * dt * e_p - c["leak"] * dt * off[:3]
        off[3:] += c["ki_r"] * dt * e_r - c["leak"] * dt * off[3:]
        out = off.copy()
        out[:3] += c["kp_p"] * e_p
        out[3:] += c["kp_r"] * e_r
        for sl, cap in ((slice(0, 3), c["max_off_m"]), (slice(3, 6), c["max_off_rad"])):
            for v in (off, out):
                n = np.linalg.norm(v[sl])
                if n > cap:
                    v[sl] *= cap / n
        return out

    def at(self, ts):
        ts = float(np.clip(ts, self.t[0], self.t[-1]))
        i = int(np.clip(np.searchsorted(self.t, ts) - 1, 0, len(self.t) - 2))
        a = (ts - self.t[i]) / (self.t[i + 1] - self.t[i])
        lerp = lambda x: (1 - a) * x[i] + a * x[i + 1]
        f = np.clip(lerp(self.fingers) + lerp(self.finger_delta), self.plan["finger_lo"], self.plan["finger_hi"])
        return lerp(self.pos), self.slerp([ts])[0], lerp(self.vel), lerp(self.acc), lerp(self.omega), \
            lerp(self.alpha), f

    def plan_offset(self, ts):
        ts = float(np.clip(ts, self.t[0], self.t[-1]))
        return np.array([np.interp(ts, self.t, self.plan_off[:, k]) for k in range(6)])

    def wrist_command(self, ts, off=None):
        p, r, v, acc, w, al, f = self.at(ts + self.cfg["lead_s"])
        po = self.plan_offset(ts)
        off = po if off is None else off + po
        if np.any(off != 0):
            c_ref, _ = self.object_ref(ts)
            ro = R.from_rotvec(off[3:])
            p = c_ref + ro.apply(p - c_ref) + off[:3]
            r = ro * r
        s = self.servo
        ff = self.cfg["ff"]
        pc = p + ff * (s["kd_translation"] * v + self.mass * acc) / s["kp_translation"]
        rc = R.from_rotvec(ff * (s["kd_rotation"] * w + self.inertia * al) / s["kp_rotation"]) * r
        return pc, rc.as_quat(scalar_first=True), f


