"""Closed-loop object correction on the wrist target.

The object pose observed in `frames.bodies` is compared with the reference object pose. The wrist target is
rotated about the observed object centre by `kr` times the orientation error and shifted by `kt` times the position
error (both clipped), so a slipping or lagging object in the grasp is driven back toward the reference.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R

from plan import quat_xyzw


class ObjectFeedback:
    def __init__(self, demo, side_object, cfg):
        self.ref = {o: demo.part_pose(o) for o in set(side_object.values())}
        self.t = np.asarray(demo.time_s)
        self.side_object = side_object
        self.cfg = cfg
        self.state = {}

    def _ref(self, obj, t):
        pos, quat = self.ref[obj]
        i = np.clip(t * 30.0, 0, len(self.t) - 1)
        i0 = int(np.floor(i)); i1 = min(i0 + 1, len(self.t) - 1); a = i - i0
        p = (1 - a) * pos[i0] + a * pos[i1]
        q0, q1 = R.from_quat(quat_xyzw(quat[i0])), R.from_quat(quat_xyzw(quat[i1]))
        rq = q0 * R.from_rotvec(a * (q0.inv() * q1).as_rotvec())
        return p, rq

    def correct(self, key, side, t, pose, obs, gate):
        """pose: wrist target [x,y,z,qw,qx,qy,qz]; obs: object body [px,py,pz,qw,qx,qy,qz,...]; gate in [0,1]."""
        c = self.cfg
        obj = self.side_object.get(side)
        if obj is None or obs is None or gate <= 0:
            return pose
        p_ref, r_ref = self._ref(obj, t)
        p_obs = np.asarray(obs[:3]); r_obs = R.from_quat(quat_xyzw(np.asarray(obs[3:7])))
        e_rot = (r_ref * r_obs.inv()).as_rotvec()       # world-frame rotation that brings obs to ref
        e_pos = p_ref - p_obs
        st = self.state.setdefault((key, side), {"rot": np.zeros(3), "pos": np.zeros(3)})
        a = c.get("alpha", 0.5)                          # low-pass on the correction
        rot_c = gate * c.get("kr", 0.0) * e_rot
        n = np.linalg.norm(rot_c); lim = np.radians(c.get("max_rot_deg", 15.0))
        if n > lim:
            rot_c *= lim / n
        pos_c = gate * c.get("kt", 0.0) * e_pos
        n = np.linalg.norm(pos_c); lim = c.get("max_pos_m", 0.02)
        if n > lim:
            pos_c *= lim / n
        st["rot"] = (1 - a) * st["rot"] + a * rot_c
        st["pos"] = (1 - a) * st["pos"] + a * pos_c
        Rc = R.from_rotvec(st["rot"])
        wp = np.asarray(pose[:3]); wr = R.from_quat(quat_xyzw(np.asarray(pose[3:7])))
        new_p = p_obs + Rc.apply(wp - p_obs) + st["pos"]
        x, y, z, w = (Rc * wr).as_quat()
        return np.r_[new_p, w, x, y, z]


def make_local_hook(task, cfg, sim):
    """Hook for local_eval.rollout that applies ObjectFeedback using the simulator's true object pose."""
    from grasp import window
    fbc = cfg.get("feedback")
    if not fbc:
        return None
    fb = ObjectFeedback(task.demo, fbc["objects"], fbc)
    gates = {s: window(len(task.demo.time_s), *fbc["win"][s]) for s in fbc["objects"]}
    bid = {s: sim.m.body(f"object_{o}").id for s, o in fbc["objects"].items()}

    def hook(s, t, pose, fing, sim):
        if s not in fbc["objects"]:
            return pose, fing
        obs = np.r_[sim.d.xpos[bid[s]], sim.d.xquat[bid[s]]]
        g = float(np.interp(t * 30, np.arange(len(gates[s])), gates[s]))
        return fb.correct(0, s, t, pose, obs, g), fing
    return hook
