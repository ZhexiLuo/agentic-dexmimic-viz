"""Closed-loop layer on top of the offline plan.

The bench's pose servo is compliant (kp 300 N/m on a ~3.2 kg carriage), so contact forces push the wrist away from
the planned grasp pose. This layer observes the wrist pose (robot_q) and adds extra proportional + integral action
on the wrist pose error, making the wrist effectively stiffer while keeping the servo's own damping.
"""

import numpy as np
from scipy.spatial.transform import Rotation

CTRL_DEFAULTS = dict(
    kp_pos=1.0,      # extra proportional gain, in units of the servo's own kp (1.0 doubles the stiffness)
    ki_pos=4.0,      # integral gain [1/s]
    kp_rot=1.0,
    ki_rot=4.0,
    i_limit_pos=0.05,  # [m] clamp of integral term
    i_limit_rot=0.35,  # [rad]
    corr_limit_pos=0.06,
    corr_limit_rot=0.5,
    # object-level correction (rigid transform of the wrist about the observed object) while in contact
    obj_kp_pos=0.5, obj_ki_pos=2.0, obj_kp_rot=0.5, obj_ki_rot=2.0,
    obj_lim_pos=0.03, obj_lim_rot=0.35,
    near_m=0.12, near_far_m=0.20,  # wrist-object distance gate of the object correction
)


def _clip_norm(v, lim):
    n = np.linalg.norm(v)
    return v * (lim / n) if n > lim else v


class Controller:
    def __init__(self, plan, params=None):
        self.plan = plan
        self.p = dict(CTRL_DEFAULTS, **(params or {}))
        self.state = {}

    def reset(self, key):
        self.state[key] = {s: dict(ip=np.zeros(3), ir=np.zeros(3)) for s in self.plan.sides}
        self.state[key]["obj"] = dict(ip=np.zeros(3), ir=np.zeros(3))

    def command(self, key, t_now, t_target, dt, wrist_obs, obj_obs=None):
        """wrist_obs: {side: (pos(3), wxyz(4))} observed now; obj_obs: (pos, wxyz) of the object. Returns targets."""
        if key not in self.state:
            self.reset(key)
        tg = self.plan.targets(t_target)
        p = self.p
        # object-level error -> rigid correction (dr about the object, dp) applied to contacting hands
        corr = None
        if obj_obs is not None:
            so = self.state[key]["obj"]
            o_pos = np.asarray(obj_obs[0]); Ro = Rotation.from_quat(np.asarray(obj_obs[1]) / np.linalg.norm(obj_obs[1]), scalar_first=True)
            r_pos, Rr = self.plan.object_ref(t_now)
            e_p = r_pos - o_pos
            e_r = (Rr * Ro.inv()).as_rotvec()
            grip = max(self.plan.grip(s, t_now) for s in self.plan.sides)
            if grip > 0.5:
                so["ip"] = _clip_norm(so["ip"] + p["obj_ki_pos"] * e_p * dt, p["obj_lim_pos"])
                so["ir"] = _clip_norm(so["ir"] + p["obj_ki_rot"] * e_r * dt, p["obj_lim_rot"])
            else:  # bleed the integrators off while nothing holds the object
                so["ip"] *= 0.98; so["ir"] *= 0.98
            dp = _clip_norm(p["obj_kp_pos"] * e_p + so["ip"], p["obj_lim_pos"])
            dr = _clip_norm(p["obj_kp_rot"] * e_r + so["ir"], p["obj_lim_rot"])
            corr = (o_pos, Rotation.from_rotvec(dr), dp)
        for side in self.plan.sides:
            if side not in wrist_obs:
                continue
            st = self.state[key][side]
            pos_obs, q_obs = wrist_obs[side]
            pk, rk = self.plan.kinematic_wrist(side, t_now)
            name = f"{side}_wrist_joint"
            cmd = list(tg[name])
            g = self.plan.grip(side, t_now) if corr is not None else 0.0
            if g > 0:  # only when the observed object is actually near this hand
                dist = np.linalg.norm(np.asarray(pos_obs) - corr[0])
                g *= float(np.clip((p["near_far_m"] - dist) / (p["near_far_m"] - p["near_m"]), 0, 1))
            if g > 0:
                o, Rc, dpo = corr
                Rc = Rotation.from_rotvec(g * Rc.as_rotvec()); dpo = g * dpo
                pk = o + Rc.apply(pk - o) + dpo; rk = Rc * rk
                cp = o + Rc.apply(np.asarray(cmd[:3]) - o) + dpo
                cq = (Rc * Rotation.from_quat(cmd[3:], scalar_first=True)).as_quat(scalar_first=True)
                cmd = [*cp.tolist(), *cq.tolist()]
            e_p = pk - np.asarray(pos_obs)
            R_obs = Rotation.from_quat(np.asarray(q_obs) / np.linalg.norm(q_obs), scalar_first=True)
            e_r = (rk * R_obs.inv()).as_rotvec()  # world frame
            st["ip"] = _clip_norm(st["ip"] + p["ki_pos"] * e_p * dt, p["i_limit_pos"])
            st["ir"] = _clip_norm(st["ir"] + p["ki_rot"] * e_r * dt, p["i_limit_rot"])
            dp = _clip_norm(p["kp_pos"] * e_p + st["ip"], p["corr_limit_pos"])
            dr = _clip_norm(p["kp_rot"] * e_r + st["ir"], p["corr_limit_rot"])
            R_cmd = Rotation.from_rotvec(dr) * Rotation.from_quat(cmd[3:], scalar_first=True)
            q = R_cmd.as_quat(scalar_first=True)
            tg[name] = [*(np.asarray(cmd[:3]) + dp).tolist(), *(q / np.linalg.norm(q)).tolist()]
        return tg
