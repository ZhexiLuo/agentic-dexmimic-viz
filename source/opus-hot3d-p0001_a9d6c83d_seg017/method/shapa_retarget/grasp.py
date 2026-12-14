"""Contact-aware grasp squeeze on top of the keypoint IK plan.

For every frame, hand and finger whose retargeted links are near the object at its reference pose, a 1-D search
finds a curl offset (added to the finger's flexion joints) that makes the finger's links penetrate the object by a
target depth. Penetrating targets are what the finger position servos turn into grip force in physics. The curl is
then smoothed in time (and extended slightly before contact onset / after release).
"""

import numpy as np
import mujoco

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# flexion joints and their relative curl weights
FLEX = {
    "thumb": {"thumb_CMC_FE": 0.3, "thumb_MCP_FE": 0.6, "thumb_IP": 1.0},
    "index": {"index_MCP_FE": 0.7, "index_PIP": 1.0, "index_DIP": 0.6},
    "middle": {"middle_MCP_FE": 0.7, "middle_PIP": 1.0, "middle_DIP": 0.6},
    "ring": {"ring_MCP_FE": 0.7, "ring_PIP": 1.0, "ring_DIP": 0.6},
    "pinky": {"pinky_MCP_FE": 0.7, "pinky_PIP": 1.0, "pinky_DIP": 0.6},
}


class GraspShaper:
    def __init__(self, scene_xml, object_body="object_target", object_joint="object_target_free"):
        m = self.m = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.d = mujoco.MjData(m)
        obj = m.body(object_body).id
        self.og = [g for g in range(m.ngeom) if m.geom_bodyid[g] == obj and (m.geom_contype[g] or m.geom_conaffinity[g])]
        self.oq = m.jnt_qposadr[m.joint(object_joint).id]
        self.ft = np.zeros(6)
        self.fg = {}
        for side in ("left", "right"):
            for f in FINGERS:
                self.fg[side, f] = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g])
                                    and m.body(m.geom_bodyid[g]).name.startswith(f"{side}_{f}")]

    def set_state(self, side, obj_pos, obj_quat, wpos, wquat, fnames, fvals):
        m, d = self.m, self.d
        d.qpos[self.oq:self.oq + 3] = obj_pos
        d.qpos[self.oq + 3:self.oq + 7] = obj_quat
        a = m.jnt_qposadr[m.joint(f"{side}_wrist_joint").id]
        d.qpos[a:a + 3] = wpos
        d.qpos[a + 3:a + 7] = wquat
        for n, v in zip(fnames, fvals):
            d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
        mujoco.mj_kinematics(m, d)

    def finger_distance(self, side, f, maxd=0.06):
        best = maxd
        for g in self.fg[side, f]:
            for go in self.og:
                best = min(best, mujoco.mj_geomDistance(self.m, self.d, g, go, maxd, self.ft))
        return best

    def shape(self, side, ik, obj_pos, obj_quat, depth=0.006, contact_band=0.012, max_curl=0.8, smooth_frames=4,
              depth_by_finger=None, log=print):
        m = self.m
        names = ik["finger_joints"]
        idx = {n: k for k, n in enumerate(names)}
        lo = np.array([m.jnt_range[m.joint(n).id][0] for n in names])
        hi = np.array([m.jnt_range[m.joint(n).id][1] for n in names])
        T = len(ik["fingers"])
        curl = np.zeros((T, 5))
        active = np.zeros((T, 5), bool)
        for t in range(T):
            base = ik["fingers"][t]
            for fi, f in enumerate(FINGERS):
                dirv = np.zeros(len(names))
                for j, wgt in FLEX[f].items():
                    dirv[idx[f"{side}_{j}"]] = wgt
                self.set_state(side, obj_pos[t], obj_quat[t], ik["pos"][t], ik["quat"][t], names, base)
                d0 = self.finger_distance(side, f)
                if d0 > contact_band:
                    continue
                active[t, fi] = True
                tgt = -(depth_by_finger or {}).get(f, depth)

                def dist(c):
                    self.set_state(side, obj_pos[t], obj_quat[t], ik["pos"][t], ik["quat"][t], names,
                                   np.clip(base + c * dirv, lo, hi))
                    return self.finger_distance(side, f)
                # bisection on c in [-0.5, max_curl]: distance decreases with curl (approximately)
                a, b = -0.5, max_curl
                if dist(b) > tgt:
                    curl[t, fi] = b
                    continue
                if dist(a) < tgt:
                    curl[t, fi] = a
                    continue
                for _ in range(12):
                    c = 0.5 * (a + b)
                    if dist(c) > tgt:
                        a = c
                    else:
                        b = c
                curl[t, fi] = 0.5 * (a + b)
        # fill inactive frames with 0 and smooth: dilate activity by a few frames
        out = curl.copy()
        for fi in range(5):
            col = out[:, fi]
            act = active[:, fi]
            # dilate: frames within smooth_frames of active get nearest active curl value
            for t in range(T):
                if not act[t]:
                    near = [k for k in range(max(0, t - smooth_frames), min(T, t + smooth_frames + 1)) if act[k]]
                    if near:
                        k = min(near, key=lambda k: abs(k - t))
                        col[t] = curl[k, fi] * (1 - abs(k - t) / (smooth_frames + 1))
            # moving average
            ker = np.ones(5) / 5
            out[:, fi] = np.convolve(np.pad(col, 2, mode="edge"), ker, mode="valid")
        fingers = ik["fingers"].copy()
        for fi, f in enumerate(FINGERS):
            for j, wgt in FLEX[f].items():
                fingers[:, idx[f"{side}_{j}"]] += out[:, fi] * wgt
        fingers = np.clip(fingers, lo, hi)
        log(f"{side} curl stats: active frac {active.mean(0).round(2)}, mean curl {out.mean(0).round(3)}")
        return fingers, out, active

