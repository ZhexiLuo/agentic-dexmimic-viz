"""Grasp-closure refinement of the retargeted plan (offline planning step).

The plain keypoint IK puts the fingers around the object without a force-closing grasp: contacts end up one-sided,
so a squeeze ejects the object instead of holding it. For every frame and hand this module runs a small random +
coordinate search over (wrist translation, per-finger curl corrections) against a kinematic cost:

  * keypoint plausibility: keep the 21 benchmark keypoints near the human reference,
  * contact depth: each finger's closest link should sit a target depth inside the object,
  * opposition: the object-surface normals seen by the thumb and the fingers should point against each other, so the
    grip closes rather than pushes the object sideways.
"""

import numpy as np
import mujoco

from grasp import FINGERS, FLEX


class ClosureOptimizer:
    def __init__(self, scene_xml, side, finger_joints, keypoint_bodies, object_body="object_target"):
        self.m = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.d = mujoco.MjData(self.m)
        self.side = side
        self.names = list(finger_joints)
        self.idx = {n: k for k, n in enumerate(self.names)}
        self.qadr = np.array([self.m.jnt_qposadr[self.m.joint(n).id] for n in self.names])
        self.lo = np.array([self.m.jnt_range[self.m.joint(n).id][0] for n in self.names])
        self.hi = np.array([self.m.jnt_range[self.m.joint(n).id][1] for n in self.names])
        self.wadr = self.m.jnt_qposadr[self.m.joint(f"{side}_wrist_joint").id]
        self.wrist_body = self.m.body(f"{side}_hand_C_MC").id
        self.kp = [self.m.body(b).id for b in keypoint_bodies]
        obj = self.m.body(object_body).id
        self.og = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == obj
                   and (self.m.geom_contype[g] or self.m.geom_conaffinity[g])]
        self.fg = {f: [g for g in range(self.m.ngeom) if (self.m.geom_contype[g] or self.m.geom_conaffinity[g])
                       and self.m.body(self.m.geom_bodyid[g]).name.startswith(f"{side}_{f}")] for f in FINGERS}
        self.ft = np.zeros(6)
        self.dirs = {}
        for f in FINGERS:
            v = np.zeros(len(self.names))
            for j, w in FLEX[f].items():
                v[self.idx[f"{side}_{j}"]] = w
            self.dirs[f] = v
        self.oq = self.m.jnt_qposadr[self.m.joint("object_target_free").id]

    # -- kinematics --------------------------------------------------------------------------------------------
    def _kin(self, pos, quat, fingers):
        d = self.d
        a = self.wadr
        d.qpos[a:a + 3] = pos
        d.qpos[a + 3:a + 7] = quat
        d.qpos[self.qadr] = fingers
        mujoco.mj_kinematics(self.m, d)

    def keypoints(self):
        out = np.empty((21, 3))
        out[0] = self.d.xpos[self.wrist_body]
        out[1:] = self.d.xpos[self.kp]
        return out

    def contacts(self, maxd=0.03):
        """Per finger: (min separation, closest point on the object or None, outward surface normal or None)."""
        out = {}
        for f in FINGERS:
            best = (maxd, None, None, None)
            for g in self.fg[f]:
                for go in self.og:
                    self.ft[:] = np.nan
                    dist = float(mujoco.mj_geomDistance(self.m, self.d, g, go, maxd, self.ft))
                    pt = self.ft[:3].copy()
                    if not np.isfinite(pt).all():
                        pt = None
                    if dist < best[0]:
                        best = (dist, pt, go, g)
            dist, pt, go, _ = best
            if pt is None:
                out[f] = (maxd, None, None)
                continue
            gpos = self.d.geom_xpos[go].copy()
            Rg = self.d.geom_xmat[go].reshape(3, 3)
            loc = Rg.T @ (pt - gpos)
            mid = self.m.geom_dataid[go]
            v = self.m.mesh_vert[self.m.mesh_vertadr[mid]:self.m.mesh_vertadr[mid] + self.m.mesh_vertnum[mid]]
            k = np.argmin(np.linalg.norm(v - loc, axis=1))
            n = Rg @ (loc - v[k])
            nn = np.linalg.norm(n)
            out[f] = (dist, pt, n / nn if nn > 1e-9 else np.zeros(3))
        return out

    def evaluate(self, x, obj_pos, target_kp, quat, kp_weight, depth, band=0.02):
        pos = x[:3]
        fingers = np.clip(x[3:3 + len(self.names)], self.lo, self.hi)
        self._kin(pos, quat, fingers)
        self.d.qpos[self.oq:self.oq + 3] = obj_pos
        w = np.array([2.0] + [1.0] * 20)
        w[[4, 8, 12, 16, 20]] = 1.6
        kp = np.linalg.norm(self.keypoints() - target_kp, axis=1)
        cost = kp_weight * float((w * kp).mean())
        c = self.contacts(band)
        th = c["thumb"]
        for f in FINGERS:
            dist, pt, n = c[f]
            if pt is None:
                cost += 4.0 * max(0.0, dist - 0.004) + 0.5 * max(0.0, dist - 0.02) ** 2
                continue
            cost += 25.0 * abs(dist - depth) + 3.0 * max(0.0, dist - 0.002)
        if th[1] is not None:
            for f in FINGERS[1:]:
                dist, pt, n = c[f]
                if pt is None or n is None:
                    continue
                dot = float(th[2] @ n)
                pen = max(0.0, 0.008 + min(0.0, dist)) + max(0.0, 0.008 + min(0.0, th[0]))
                cost += 18.0 * (1.0 + dot) * pen
        return cost, c

    def solve_frame(self, obj_pos, obj_quat, target_kp, pos0, quat, fingers0, *, depth=-0.004, kp_weight=8.0,
                    seed=0, n_random=24):
        self.d.qpos[self.oq:self.oq + 3] = obj_pos
        self.d.qpos[self.oq + 3:self.oq + 7] = obj_quat
        rng = np.random.default_rng(seed)
        nf = len(self.names)
        x = np.concatenate([np.asarray(pos0, float), np.asarray(fingers0, float)])
        best, _ = self.evaluate(x, obj_pos, target_kp, quat, kp_weight, depth)
        for _ in range(n_random):
            c = rng.uniform(0.0, 0.9)
            f = np.asarray(fingers0, float).copy()
            for name in FINGERS:
                f = f + rng.uniform(0.6, 1.2) * c * self.dirs[name]
            trial = np.concatenate([np.asarray(pos0, float) + rng.normal(0, 0.012, 3), np.clip(f, self.lo, self.hi)])
            cost, _ = self.evaluate(trial, obj_pos, target_kp, quat, kp_weight, depth)
            if cost < best:
                best, x = cost, trial
        for _ in range(8):
            improved = False
            for step in (0.012, 0.006, 0.003):
                for axis in range(3):
                    for sgn in (1, -1):
                        trial = x.copy()
                        trial[axis] += sgn * step
                        cost, _ = self.evaluate(trial, obj_pos, target_kp, quat, kp_weight, depth)
                        if cost < best - 1e-6:
                            best, x, improved = cost, trial, True
            for step in (0.4, 0.2, 0.1, 0.05):
                for name in FINGERS:
                    for sgn in (1, -1):
                        trial = x.copy()
                        trial[3:3 + nf] = np.clip(trial[3:3 + nf] + sgn * step * self.dirs[name], self.lo, self.hi)
                        cost, _ = self.evaluate(trial, obj_pos, target_kp, quat, kp_weight, depth)
                        if cost < best - 1e-6:
                            best, x, improved = cost, trial, True
            if not improved:
                break
        cost, c = self.evaluate(x, obj_pos, target_kp, quat, kp_weight, depth)
        return {"pos": x[:3].copy(), "quat": np.asarray(quat, float), "fingers": np.clip(x[3:3 + nf], self.lo, self.hi),
                "cost": best, "sep": {f: c[f][0] for f in FINGERS},
                "dot": {f: (float(c["thumb"][2] @ c[f][2]) if c[f][1] is not None and c["thumb"][1] is not None else None)
                        for f in FINGERS[1:]}}
