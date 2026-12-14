"""Grasp shaping: during the reference lift window, push each wrist target toward the object's reference centre of
mass (servo penetration -> normal force) and curl the fingers, so the two hands squeeze the object between them."""
import numpy as np
from scipy.spatial.transform import Rotation as R

FLEX_KEYS = ("MCP_FE", "PIP", "DIP", "IP")


class Squeezer:
    def __init__(self, model, task, params=None):
        p = {"depth": {"left": 0.0, "right": 0.0}, "curl": 0.25, "ramp_s": 0.4, "lift_dz": 0.01, "pre_s": 0.25, "k_obj": 0.0, "obj_max": 0.08,
             "share": {"left": 0.7, "right": 0.5}, "mass": 1.893, "kp_t": 300.0, "hold": {"left": 0.0, "right": 0.0}}
        p.update(params or {})
        self.p = p
        demo = task.demo
        pos, quat = demo.part_pose(demo.part_order[0])
        pos = np.asarray(pos); quat = np.asarray(quat)
        self.hz = 30.0
        com = model.body_ipos[model.body("object_" + demo.part_order[0]).id]
        self.com = R.from_quat(quat[:, [1, 2, 3, 0]]).apply(com) + pos
        self.pos = pos
        vz = np.gradient(self.com[:, 2], 1 / self.hz)
        az = np.gradient(vz, 1 / self.hz)
        kk = np.ones(5) / 5
        self.az = np.convolve(np.pad(az, 2, mode="edge"), kk, "valid")
        lifted = (pos[:, 2] - pos[0, 2]) > p["lift_dz"]
        # smooth window: dilate by pre_s, then build a ramped gain on the 30 Hz grid
        n = len(pos); w = np.zeros(n)
        pre = int(p["pre_s"] * self.hz)
        for i in np.where(lifted)[0]:
            w[max(0, i - pre):min(n, i + pre + 1)] = 1.0
        k = max(1, int(p["ramp_s"] * self.hz))
        ker = np.ones(k) / k
        self.gain = np.convolve(np.pad(w, (k // 2, k - 1 - k // 2), mode="edge"), ker, "valid")
        self.flex = None
        self.held = {}
        self.names = {}

    def set_finger_names(self, side, names):
        self.names[side] = np.array([any(k in n for k in FLEX_KEYS) and "pinky_CMC" not in n for n in names])

    def window(self, t):
        f = np.clip(t * self.hz, 0, len(self.gain) - 1)
        i = int(min(np.floor(f), len(self.gain) - 2)); u = f - i
        return (1 - u) * self.gain[i] + u * self.gain[i + 1], i

    def __call__(self, side, t, p, q, fingers, obj_pos=None):
        g, i = self.window(t)
        if g <= 0:
            self.held.pop(side, None)
            return p, fingers
        if obj_pos is not None and self.p["k_obj"] > 0:
            f = np.clip(t * self.hz, 0, len(self.pos) - 1); j = int(min(np.floor(f), len(self.pos) - 2)); u = f - j
            e = (1 - u) * self.pos[j] + u * self.pos[j + 1] - obj_pos
            c = self.p["k_obj"] * e
            nrm = np.linalg.norm(c)
            if nrm > self.p["obj_max"]:
                c *= self.p["obj_max"] / nrm
            p = p + g * c
        load = self.p["share"][side] * self.p["mass"] * (9.81 + self.az[i]) / self.p["kp_t"]
        p = p + g * np.array([0.0, 0.0, load])
        d = self.com[i] - p
        dist = np.linalg.norm(d)
        p = p + g * self.p["depth"][side] * d / max(dist, 1e-6)
        if side in self.names:
            curl = self.p["curl"][side] if isinstance(self.p["curl"], dict) else self.p["curl"]
            fingers = fingers + g * curl * self.names[side]
            hk = self.p["hold"][side]
            if hk > 0:
                if g > 0.95:
                    prev = self.held.get(side)
                    # no-open: flexion targets never drop by more than (1-hk) of a release during the hold window
                    if prev is not None:
                        lowered = np.where(self.names[side], np.maximum(fingers, prev - (1 - hk) * np.maximum(prev - fingers, 0)), fingers)
                        fingers = lowered
                    self.held[side] = fingers.copy()
                else:
                    self.held.pop(side, None)
        return p, fingers
