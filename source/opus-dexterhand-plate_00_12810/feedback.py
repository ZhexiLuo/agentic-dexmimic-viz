"""Bounded closed-loop plate-orientation correction on top of the open-loop plan replay.

The wrist pose from the plan is rotated about the observed plate centre by an integral correction
Delta that drives the observed plate orientation towards its reference; |Delta| is clamped (max_deg) so the
hand keypoints stay close to the human hand.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from main import Controller


class FeedbackController(Controller):
    uses_obs = True

    def __init__(self, task, plan, hello, cfg, obj_ref_pos, obj_ref_quat, obj_qadr=0):
        super().__init__(task, plan, hello, cfg)
        self.ref_t = np.asarray(task.demo.time_s)
        self.obj_pos = obj_ref_pos
        self.obj_rot = Rotation.from_quat(obj_ref_quat, scalar_first=True)
        self.delta = np.zeros(3)
        self.last_t = 0.0
        self.obj_qadr = obj_qadr

    def correct(self, t, out, obj_pose):
        cfg = self.cfg
        i = int(np.clip(round(t * 30), 0, len(self.ref_t) - 1))
        R_obs = Rotation.from_quat(obj_pose[3:], scalar_first=True)
        err = (self.obj_rot[i] * R_obs.inv()).as_rotvec()
        if np.linalg.norm(obj_pose[:3] - self.obj_pos[i]) > cfg.get("fb_drop_m", 0.06):
            err = np.zeros(3)   # object lost: stop correcting, bleed off
            self.delta *= 0.98
        dt = t - self.last_t
        self.last_t = t
        self.delta = self.delta + cfg.get("fb_ki", 2.0) * dt * err
        lim = np.radians(cfg.get("fb_max_deg", 20.0))
        n = np.linalg.norm(self.delta)
        if n > lim:
            self.delta *= lim / n
        D = Rotation.from_rotvec(self.delta + cfg.get("fb_kp", 0.3) * err)
        w = np.asarray(out[self.wrist_joint], dtype=float)
        c = obj_pose[:3]
        p = c + D.apply(w[:3] - c)
        q = (D * Rotation.from_quat(w[3:], scalar_first=True)).as_quat(scalar_first=True)
        out[self.wrist_joint] = [float(x) for x in p] + [float(x) for x in q]
        return out

    def targets(self, t, obs=None, obj_pose=None):
        out = super().targets(t)
        if obj_pose is None and obs is not None:
            obj_pose = obs["qpos"][self.obj_qadr:self.obj_qadr + 7]
        if obj_pose is None:
            return out
        return self.correct(t, out, np.asarray(obj_pose, dtype=float))
