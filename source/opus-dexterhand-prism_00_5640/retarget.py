"""Kinematic retargeting: per-frame damped least-squares IK of the robot hand onto the 21 MANO keypoints.

The robot keypoints are the bench's tracking points (wrist measurement frame origin + 4 bodies per finger);
the human points are MANO-21 reordered wrist, thumb..pinky. The wrist orientation is regularized toward the
MANO wrist under the bench's axis correspondence.
"""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
KP_BODIES = {"thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
             **{f: [f"{f}_PP", f"{f}_MP", f"{f}_DP", f"{f}_fingertip"] for f in FINGERS[1:]}}
MANO_AXES = {"right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
             "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)}
FINGERTIP_IDX = [4, 8, 12, 16, 20]


def keypoint_bodies(side):
    return [f"{side}_hand_C_MC"] + [f"{side}_{b}" for f in FINGERS for b in KP_BODIES[f]]


def human_keypoints(demo, side):
    return np.asarray(demo.hands[side].joints_m)[:, MANO_KEYPOINT_INDICES]


def human_wrist_rot(demo, side):
    q = np.asarray(demo.hands[side].mano_quat)[:, 0]
    Rm = R.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
    return Rm @ MANO_AXES[side].T  # wrist measurement frame rotation


class HandIK:
    def __init__(self, model, side):
        self.m = model
        self.d = mujoco.MjData(model)
        self.side = side
        self.bids = [model.body(n).id for n in keypoint_bodies(side)]
        jw = model.joint(f"{side}_wrist_joint")
        self.wq, self.wv = jw.qposadr[0], jw.dofadr[0]
        self.fj = [model.joint(j).id for j in range(model.njnt)
                   if model.joint(j).name.startswith(side + "_") and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        self.fq = np.array([model.jnt_qposadr[j] for j in self.fj])
        self.fv = np.array([model.jnt_dofadr[j] for j in self.fj])
        self.lo = model.jnt_range[self.fj, 0]
        self.hi = model.jnt_range[self.fj, 1]
        self.dofs = np.concatenate([np.arange(self.wv, self.wv + 6), self.fv])

    def fk(self, qpos):
        self.d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.bids].copy()

    def solve(self, qpos, target, wrist_rot, iters=30, w_rot=0.02, w_reg=1e-3, q_prev=None, weights=None):
        """qpos: full model qpos (warm start). Returns updated qpos and keypoint errors."""
        m, d = self.m, self.d
        qpos = qpos.copy()
        n = len(self.dofs)
        wts = np.ones(21) if weights is None else weights
        jacp = np.zeros((3, m.nv))
        for _ in range(iters):
            d.qpos[:] = qpos
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rows, res = [], []
            for k, b in enumerate(self.bids):
                mujoco.mj_jacBody(m, d, jacp, None, b)
                rows.append(wts[k] * jacp[:, self.dofs])
                res.append(wts[k] * (target[k] - d.xpos[b]))
            # wrist orientation regularizer (world-frame rotation error)
            Rc = d.xmat[self.bids[0]].reshape(3, 3)
            e = R.from_matrix(wrist_rot @ Rc.T).as_rotvec()
            Jr = np.zeros((3, n)); Jr[:, 3:6] = np.eye(3)  # free joint angular dofs are world? handled below
            # free-joint angular velocity is in the body frame: world omega = Rc @ w_body
            Jr[:, 3:6] = Rc
            rows.append(w_rot * Jr); res.append(w_rot * e)
            J = np.vstack(rows); r = np.concatenate(res)
            H = J.T @ J + w_reg * np.eye(n)
            H[:6, :6] += 0 * np.eye(6)
            dx = np.linalg.solve(H, J.T @ r)
            # integrate
            v = np.zeros(m.nv); v[self.dofs] = dx
            mujoco.mj_integratePos(m, qpos, v, 1.0)
            qpos[self.fq] = np.clip(qpos[self.fq], self.lo, self.hi)
            if np.linalg.norm(dx) < 1e-6:
                break
        p = self.fk(qpos)
        err = np.linalg.norm(p - target, axis=1)
        return qpos, err


PAD_XYZ = {"thumb": [0.001396, 0.0, 0.000319], "index": [0.003567, 0.0, -0.001245],
           "middle": [0.003567, 0.0, -0.001245], "ring": [0.003567, 0.0, -0.001245],
           "pinky": [0.003567, 0.0, -0.001245]}
TIP_MANO_VERTS = [766, 327, 442, 578, 694]


class ContactIK(HandIK):
    """Keypoint IK + finger-pad contact with the reference-posed object (signed distance of a convex prism)."""

    def __init__(self, model, side, sdf):
        super().__init__(model, side)
        self.sdf = sdf
        self.pad_b = [model.body(f"{side}_{f}_fingertip").id for f in FINGERS]
        self.pad_p = [np.array(PAD_XYZ[f]) for f in FINGERS]
        # one-sided clearance bodies (finger links, palm): keypoint bodies except the tips
        self.clear_b = [b for k, b in enumerate(self.bids) if k not in FINGERTIP_IDX]

    def solve_contact(self, qpos, target, wrist_rot, obj_p, obj_R, contact_w, depth=0.004, iters=20,
                      w_kp=1.0, w_c=3.0, w_rot=0.02, w_reg=1e-3, clear=0.008, w_clear=3.0):
        m, d = self.m, self.d
        qpos = qpos.copy()
        n = len(self.dofs)
        jacp = np.zeros((3, m.nv))
        for _ in range(iters):
            d.qpos[:] = qpos
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rows, res = [], []
            for k, b in enumerate(self.bids):
                mujoco.mj_jacBody(m, d, jacp, None, b)
                rows.append(w_kp * jacp[:, self.dofs]); res.append(w_kp * (target[k] - d.xpos[b]))
            for f, (b, pl) in enumerate(zip(self.pad_b, self.pad_p)):
                x = d.xpos[b] + d.xmat[b].reshape(3, 3) @ pl
                s, nl = self.sdf(obj_R.T @ (x - obj_p))
                nw = obj_R @ nl
                mujoco.mj_jac(m, d, jacp, None, x, b)
                if contact_w[f] > 0:
                    w = w_c * contact_w[f]
                    rows.append(w * (nw @ jacp[:, self.dofs])[None]); res.append([w * (-depth - s)])
                elif s < 0.002:
                    rows.append(w_clear * (nw @ jacp[:, self.dofs])[None]); res.append([w_clear * (0.002 - s)])
            for b in self.clear_b:
                x = d.xpos[b]
                s, nl = self.sdf(obj_R.T @ (x - obj_p))
                if s < clear:
                    mujoco.mj_jacBody(m, d, jacp, None, b)
                    rows.append(w_clear * ((obj_R @ nl) @ jacp[:, self.dofs])[None]); res.append([w_clear * (clear - s)])
            Rc = d.xmat[self.bids[0]].reshape(3, 3)
            e = R.from_matrix(wrist_rot @ Rc.T).as_rotvec()
            Jr = np.zeros((3, n)); Jr[:, 3:6] = Rc
            rows.append(w_rot * Jr); res.append(w_rot * e)
            J = np.vstack(rows); r = np.concatenate(res)
            dx = np.linalg.solve(J.T @ J + w_reg * np.eye(n), J.T @ r)
            v = np.zeros(m.nv); v[self.dofs] = dx
            mujoco.mj_integratePos(m, qpos, v, 1.0)
            qpos[self.fq] = np.clip(qpos[self.fq], self.lo, self.hi)
            if np.linalg.norm(dx) < 1e-6:
                break
        p = self.fk(qpos)
        return qpos, np.linalg.norm(p - target, axis=1)


class GeomContactIK(HandIK):
    """Keypoint IK with exact collision-geometry distances to the object placed at its reference pose.

    Finger pads (elastomer geoms) flagged in contact are driven to a small penetration `depth` (grip squeeze);
    every other hand geom is kept at distance >= `clear` from the object.
    """

    def __init__(self, model, side, obj_joint, obj_geom):
        super().__init__(model, side)
        self.oq = model.joint(obj_joint).qposadr[0]
        self.og = model.geom(obj_geom).id
        self.pads = [model.geom(f"{side}_{f}_elastomer").id for f in FINGERS]
        self.pad_b = [model.body(f"{side}_{f}_fingertip").id for f in FINGERS]
        self.pad_p = [np.array(PAD_XYZ[f]) for f in FINGERS]
        self.hand_geoms = [g for g in range(model.ngeom) if model.geom_contype[g]
                           and model.body(model.geom_bodyid[g]).name.startswith(side + "_")]
        self._ft = np.zeros(6)

    def solve_geom(self, qpos, target, wrist_rot, obj_pose, contact_w, depth=0.003, iters=20, w_kp=1.0,
                   w_c=3.0, w_rot=0.02, w_reg=1e-3, clear=0.0, w_clear=5.0, kp_weights=None):
        m, d = self.m, self.d
        qpos = qpos.copy()
        qpos[self.oq:self.oq + 7] = obj_pose
        n = len(self.dofs)
        jacp = np.zeros((3, m.nv))
        kw = np.ones(21) if kp_weights is None else kp_weights
        for _ in range(iters):
            d.qpos[:] = qpos
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rows, res = [], []
            for k, b in enumerate(self.bids):
                mujoco.mj_jacBody(m, d, jacp, None, b)
                w = w_kp * kw[k]
                rows.append(w * jacp[:, self.dofs]); res.append(w * (target[k] - d.xpos[b]))
            for g in self.hand_geoms:
                dist = mujoco.mj_geomDistance(m, d, g, self.og, 0.03, self._ft)
                if dist >= 0.03:
                    continue
                u = self._ft[3:] - self._ft[:3]
                nu = np.linalg.norm(u)
                if nu < 1e-9:
                    continue
                u = u / nu * (1.0 if dist >= 0 else -1.0)
                if g in self.pads and contact_w[self.pads.index(g)] > 0:
                    w, goal = w_c * contact_w[self.pads.index(g)], -depth
                elif dist < clear:
                    w, goal = w_clear, clear
                else:
                    continue
                mujoco.mj_jac(m, d, jacp, None, self._ft[:3], m.geom_bodyid[g])
                rows.append(w * (-u @ jacp[:, self.dofs])[None]); res.append([w * (goal - dist)])
            if hasattr(self, "extra_rows") and getattr(self, "_pad_targets", None) is not None:
                self.extra_rows(rows, res, jacp)
            Rc = d.xmat[self.bids[0]].reshape(3, 3)
            e = R.from_matrix(wrist_rot @ Rc.T).as_rotvec()
            Jr = np.zeros((3, n)); Jr[:, 3:6] = Rc
            rows.append(w_rot * Jr); res.append(w_rot * e)
            J = np.vstack(rows); r = np.concatenate(res)
            dx = np.linalg.solve(J.T @ J + w_reg * np.eye(n), J.T @ r)
            dx = np.clip(dx, -0.05, 0.05)
            v = np.zeros(m.nv); v[self.dofs] = dx
            mujoco.mj_integratePos(m, qpos, v, 1.0)
            qpos[self.fq] = np.clip(qpos[self.fq], self.lo, self.hi)
            if np.linalg.norm(dx) < 1e-6:
                break
        p = self.fk(qpos)
        return qpos, np.linalg.norm(p - target, axis=1)


class PadIK(GeomContactIK):
    """GeomContactIK plus full 3D targets for finger pads in contact (human pad projected on the object surface)."""

    def solve_pad(self, qpos, target, wrist_rot, obj_pose, contact_w, pad_targets, w_pad=4.0, **kw):
        self._pad_targets, self._contact_w, self._w_pad = pad_targets, contact_w, w_pad
        return self.solve_geom(qpos, target, wrist_rot, obj_pose, contact_w, **kw)

    def extra_rows(self, rows, res, jacp):
        m, d = self.m, self.d
        for f, b in enumerate(self.pad_b):
            cw = self._contact_w[f]
            if cw <= 0:
                continue
            x = d.xpos[b] + d.xmat[b].reshape(3, 3) @ self.pad_p[f]
            mujoco.mj_jac(m, d, jacp, None, x, b)
            w = self._w_pad * cw
            rows.append(w * jacp[:, self.dofs]); res.append(w * (self._pad_targets[f] - x))


class VertexPadIK(PadIK):
    """PadIK whose object clearance uses an analytic object signed-distance function evaluated on the vertices
    of every hand collision mesh (deepest vertex per geom), which gives correct gradients for deep penetration."""

    def __init__(self, model, side, obj_joint, obj_geom, sdf, max_verts=48):
        super().__init__(model, side, obj_joint, obj_geom)
        self.sdf = sdf
        self.gverts = {}
        for g in self.hand_geoms:
            mid = model.geom_dataid[g]
            if mid < 0:
                continue
            a, n = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
            v = model.mesh_vert[a:a + n].astype(float)
            if len(v) > max_verts:
                v = v[np.linspace(0, len(v) - 1, max_verts).astype(int)]
            self.gverts[g] = v

    def solve_geom(self, qpos, target, wrist_rot, obj_pose, contact_w, depth=0.003, iters=20, w_kp=1.0,
                   w_c=3.0, w_rot=0.02, w_reg=1e-3, clear=0.0, w_clear=5.0, kp_weights=None):
        m, d = self.m, self.d
        qpos = qpos.copy()
        qpos[self.oq:self.oq + 7] = obj_pose
        op = np.asarray(obj_pose[:3]); oR = R.from_quat(np.asarray(obj_pose)[[4, 5, 6, 3]]).as_matrix()
        n = len(self.dofs)
        jacp = np.zeros((3, m.nv))
        kw = np.ones(21) if kp_weights is None else kp_weights
        for _ in range(iters):
            d.qpos[:] = qpos
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rows, res = [], []
            for k, b in enumerate(self.bids):
                mujoco.mj_jacBody(m, d, jacp, None, b)
                w = w_kp * kw[k]
                rows.append(w * jacp[:, self.dofs]); res.append(w * (target[k] - d.xpos[b]))
            for g, v in self.gverts.items():
                xw = d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T
                s, nl = self.sdf((xw - op) @ oR)
                k = int(np.argmin(s)); dist = s[k]
                if dist >= 0.03:
                    continue
                if g in self.pads and contact_w[self.pads.index(g)] > 0:
                    w, goal = w_c * contact_w[self.pads.index(g)], -depth
                elif dist < clear:
                    w, goal = w_clear, clear
                else:
                    continue
                nw = oR @ nl[k]
                mujoco.mj_jac(m, d, jacp, None, xw[k], m.geom_bodyid[g])
                rows.append(w * (nw @ jacp[:, self.dofs])[None]); res.append([w * (goal - dist)])
            if getattr(self, "_pad_targets", None) is not None:
                self.extra_rows(rows, res, jacp)
            Rc = d.xmat[self.bids[0]].reshape(3, 3)
            e = R.from_matrix(wrist_rot @ Rc.T).as_rotvec()
            Jr = np.zeros((3, n)); Jr[:, 3:6] = Rc
            rows.append(w_rot * Jr); res.append(w_rot * e)
            J = np.vstack(rows); r = np.concatenate(res)
            dx = np.linalg.solve(J.T @ J + w_reg * np.eye(n), J.T @ r)
            dx = np.clip(dx, -0.05, 0.05)
            v_ = np.zeros(m.nv); v_[self.dofs] = dx
            mujoco.mj_integratePos(m, qpos, v_, 1.0)
            qpos[self.fq] = np.clip(qpos[self.fq], self.lo, self.hi)
            if np.linalg.norm(dx) < 1e-6:
                break
        p = self.fk(qpos)
        return qpos, np.linalg.norm(p - target, axis=1)
