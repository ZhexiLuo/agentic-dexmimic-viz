"""Contact-aware refinement of the keypoint IK.

For each frame, fingers whose human fingertip touches the object are driven to a small signed distance
(slight penetration) from the object's collision hulls, while all other hand geoms are pushed out of the object and
the table; the 21-keypoint tracking term stays in the objective so the hand remains close to the human reference.
Object pose is the reference pose of that frame. Gradients use the closest-point normal and the point Jacobian.
"""
import numpy as np
import mujoco

from ik import HandIK, FINGERS

CONTACT_GEOMS = {f: [f"{f}_DP", f"{f}_elastomer"] for f in FINGERS}


class ContactIK(HandIK):
    def __init__(self, model, semantics, side, object_body="object_target", env_geoms=("table",)):
        super().__init__(model, semantics, side)
        m = model
        obj = m.body(object_body).id
        self.obj_jnt = m.body_jntadr[obj]
        self.obj_qadr = int(m.jnt_qposadr[self.obj_jnt])
        self.obj_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == obj and m.geom_contype[g]]
        self.env_geoms = [m.geom(n).id for n in env_geoms if n in [m.geom(i).name for i in range(m.ngeom)]]
        # hand bodies below the wrist (including wrist)
        wrist = self.wrist_body
        hand_bodies = set()
        for b in range(m.nbody):
            p = b
            while p and p != wrist:
                p = int(m.body_parentid[p])
            if p == wrist:
                hand_bodies.add(b)
        self.hand_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in hand_bodies and m.geom_contype[g]]
        self.finger_geoms = {f: [m.geom(f"{side}_{n}").id for n in CONTACT_GEOMS[f]] for f in FINGERS}
        tip_set = {g for gs in self.finger_geoms.values() for g in gs}
        self.other_geoms = [g for g in self.hand_geoms if g not in tip_set]
        self.fromto = np.zeros(6)
        self.jacp2 = np.zeros((3, m.nv))

    def _dist(self, g1, g2, dmax=0.05):
        m, d = self.m, self.d
        if np.linalg.norm(d.geom_xpos[g1] - d.geom_xpos[g2]) > m.geom_rbound[g1] + m.geom_rbound[g2] + dmax:
            return None
        self.fromto[:] = 0
        dist = mujoco.mj_geomDistance(m, d, g1, g2, dmax, self.fromto)
        if dist >= dmax:
            return None
        return dist, self.fromto.copy()

    def _min_dist(self, hand_geoms, others, dmax=0.05):
        best = None
        for g1 in hand_geoms:
            for g2 in others:
                r = self._dist(g1, g2, dmax)
                if r is not None and (best is None or r[0] < best[0]):
                    best = (r[0], r[1], g1)
        return best

    def _grad(self, dist, fromto, g1):
        """Gradient of the signed distance wrt the hand dofs (finger point moves, object fixed)."""
        p1, p2 = fromto[:3], fromto[3:]
        v = p2 - p1
        nv = np.linalg.norm(v)
        if nv < 1e-9:
            return None
        n = v / nv
        if dist < 0:
            n = -n
        mujoco.mj_jac(self.m, self.d, self.jacp2, None, p1, int(self.m.geom_bodyid[g1]))
        return -(n @ self.jacp2[:, self.dofs])

    def refine(self, target, obj_pose, q_wrist, q_fingers, contact_w, iters=40, d_target=-0.002,
               w_contact=3.0, w_avoid=5.0, clearance=0.002, kp_weights=None, damping=1e-4, finger_reg=1e-3,
               q_ref=None, w_ref=0.0):
        m, d = self.m, self.d
        d.qpos[self.obj_qadr:self.obj_qadr + 7] = obj_pose
        w = np.ones(21) if kp_weights is None else kp_weights
        qw, qf = np.array(q_wrist, float), np.array(q_fingers, float)
        nd = len(self.dofs)
        for _ in range(iters):
            d.qpos[self.qadr_wrist:self.qadr_wrist + 7] = qw
            d.qpos[self.qadr_f] = qf
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rows, res = [], []
            for k, b in enumerate(self.bodies):
                mujoco.mj_jacBody(m, d, self.jacp, None, b)
                rows.append(self.jacp[:, self.dofs] * w[k])
                res.append((target[k] - d.xpos[b]) * w[k])
            extra_J, extra_r = [], []
            for i, f in enumerate(FINGERS):
                if contact_w[i] > 0.05:
                    best = self._min_dist(self.finger_geoms[f], self.obj_geoms, 0.08)
                    if best is not None:
                        g = self._grad(*best)
                        if g is not None:
                            s = w_contact * contact_w[i]
                            extra_J.append(g * s)
                            extra_r.append(-(best[0] - d_target) * s)
                else:
                    best = self._min_dist(self.finger_geoms[f], self.obj_geoms + self.env_geoms, 0.02)
                    if best is not None and best[0] < clearance:
                        g = self._grad(*best)
                        if g is not None:
                            extra_J.append(g * w_avoid)
                            extra_r.append(-(best[0] - clearance) * w_avoid)
            for g1 in self.other_geoms:
                best = self._min_dist([g1], self.obj_geoms + self.env_geoms, 0.02)
                if best is not None and best[0] < clearance:
                    g = self._grad(*best)
                    if g is not None:
                        extra_J.append(g * w_avoid)
                        extra_r.append(-(best[0] - clearance) * w_avoid)
            # tip geoms of contact fingers must not hit the table
            for f in FINGERS:
                best = self._min_dist(self.finger_geoms[f], self.env_geoms, 0.02)
                if best is not None and best[0] < clearance:
                    g = self._grad(*best)
                    if g is not None:
                        extra_J.append(g * w_avoid)
                        extra_r.append(-(best[0] - clearance) * w_avoid)
            J = np.vstack(rows + ([np.array(extra_J)] if extra_J else []))
            r = np.concatenate(res + ([np.array(extra_r)] if extra_r else []))
            H = J.T @ J + damping * np.eye(nd)
            H[6:, 6:] += finger_reg * np.eye(nd - 6)
            gvec = J.T @ r
            if q_ref is not None and w_ref > 0:
                H[6:, 6:] += w_ref * np.eye(nd - 6)
                gvec[6:] += w_ref * (q_ref - qf)
            dq = np.clip(np.linalg.solve(H, gvec), -0.1, 0.1)
            qtmp = d.qpos.copy()
            v = np.zeros(m.nv)
            v[self.dofs] = dq
            mujoco.mj_integratePos(m, qtmp, v, 1.0)
            qw = qtmp[self.qadr_wrist:self.qadr_wrist + 7].copy()
            qw[3:] /= np.linalg.norm(qw[3:])
            qf = np.clip(qtmp[self.qadr_f], self.lo, self.hi)
            if np.abs(dq).max() < 1e-5:
                break
        return qw, qf

    def report(self, obj_pose, q_wrist, q_fingers):
        """Signed distance of each finger's tip geoms to the object."""
        d = self.d
        d.qpos[self.obj_qadr:self.obj_qadr + 7] = obj_pose
        d.qpos[self.qadr_wrist:self.qadr_wrist + 7] = q_wrist
        d.qpos[self.qadr_f] = q_fingers
        mujoco.mj_kinematics(self.m, d)
        out = []
        for f in FINGERS:
            best = self._min_dist(self.finger_geoms[f], self.obj_geoms, 0.1)
            out.append(np.nan if best is None else best[0])
        return np.array(out)
