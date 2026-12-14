"""Per-episode closed-loop controller.

Wrist: retargeted human wrist pose plus a bounded correction that moves the grasped object toward its reference
pose (treating the object as rigidly attached to the hand). Fingers: retargeted joints plus a flexion bias that
creates grasp force.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R

from main import build_targets


class Controller:
    def __init__(self, hello, plan, cfg):
        self.hello, self.plan, self.cfg = hello, plan, cfg
        self.corr_p = np.zeros(3)
        self.corr_r = np.zeros(3)
        self.extra = cfg.get("finger_bias", {})

    def step(self, frame, dt):
        cfg = self.cfg
        t = frame["time_s"] + dt * cfg.get("lookahead", 1.0)
        pos, rot, _, obj_ref = self.plan.at(t)
        body = frame.get("bodies", {}).get("object_cuboid")
        gain = cfg.get("obj_gain", 0.0)
        if body is not None and obj_ref is not None and gain > 0:
            _, _, _, obj_now_ref = self.plan.at(frame["time_s"])
            op = np.array(body[:3])
            orot = R.from_quat(body[3:7], scalar_first=True)
            ep = obj_now_ref[0] - op
            er = (obj_now_ref[1] * orot.inv()).as_rotvec()
            a = min(1.0, dt * gain)
            self.corr_p = (1 - a) * self.corr_p + a * (self.corr_p + ep)
            self.corr_r = (1 - a) * self.corr_r + a * (self.corr_r + cfg.get("rot_gain_scale", 1.0) * er)
            mp, mr = cfg.get("max_corr_m", 0.02), np.radians(cfg.get("max_corr_deg", 10.0))
            n = np.linalg.norm(self.corr_p)
            if n > mp:
                self.corr_p *= mp / n
            n = np.linalg.norm(self.corr_r)
            if n > mr:
                self.corr_r *= mr / n
        # Rotate about the object centre so orientation corrections do not translate the object.
        centre = obj_ref[0] if obj_ref is not None else pos
        rc = R.from_rotvec(self.corr_r)
        new_pos = centre + rc.apply(pos - centre) + self.corr_p
        new_rot = rc * rot
        return build_targets(self.hello, self.plan, t, extra=self.extra, wrist_override=(new_pos, new_rot))
