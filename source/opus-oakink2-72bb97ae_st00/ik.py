"""Keypoint IK: fit each robot hand (free wrist + 22 finger joints) to the 21 MANO keypoints of the demo.

The keypoints are the bench's hand-tracking correspondence: the wrist measurement frame origin followed by
four body origins per finger (thumb..pinky); the MANO joints are reordered with the same index map.
"""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
KEYPOINT_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
# MANO joint order -> wrist, thumb..pinky (4 each), identical to the bench's reorder.
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
# MANO axes expressed in the wrist measurement frame (bench correspondence).
MANO_AXES = {"right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
             "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)}
TIP_ROWS = [4, 8, 12, 16, 20]


class HandIK:
    def __init__(self, model, side, finger_joints):
        self.m, self.side = model, side
        self.d = mujoco.MjData(model)
        self.wrist_body = model.body(f"{side}_hand_C_MC").id
        self.free = model.joint(f"{side}_wrist_joint")
        self.qadr, self.vadr = int(self.free.qposadr[0]), int(self.free.dofadr[0])
        self.bodies = [model.body(f"{side}_{n}").id for f in FINGERS for n in KEYPOINT_BODIES[f]]
        self.fj = [model.joint(n) for n in finger_joints]
        self.fq = np.array([int(j.qposadr[0]) for j in self.fj])
        self.fv = np.array([int(j.dofadr[0]) for j in self.fj])
        self.lo = np.array([model.jnt_range[j.id][0] for j in self.fj])
        self.hi = np.array([model.jnt_range[j.id][1] for j in self.fj])

    def fk(self, pos, quat, q):
        d = self.d
        d.qpos[self.qadr:self.qadr + 3] = pos
        d.qpos[self.qadr + 3:self.qadr + 7] = quat
        d.qpos[self.fq] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        return np.vstack([d.xpos[self.wrist_body], d.xpos[self.bodies]])

    def jac(self):
        m, d = self.m, self.d
        cols = np.r_[np.arange(self.vadr, self.vadr + 6), self.fv]
        J = np.zeros((21 * 3, len(cols)))
        jp = np.zeros((3, m.nv))
        for k, b in enumerate([self.wrist_body] + self.bodies):
            mujoco.mj_jacBody(m, d, jp, None, b)
            J[3 * k:3 * k + 3] = jp[:, cols]
        return J

    def set_object(self, joint_name, pos, quat):
        adr = int(self.m.joint(joint_name).qposadr[0])
        self.d.qpos[adr:adr + 3] = pos
        self.d.qpos[adr + 3:adr + 7] = quat

    def clearance_rows(self, clear, ncols):
        """Penalty rows keeping the listed hand geoms `margin` away from the object's collision geoms.

        The push direction is radial from the object's symmetry axis through the hand-side witness point."""
        m, d = self.m, self.d
        rows_r, rows_J = [], []
        fromto = np.zeros(6)
        jp = np.zeros((3, m.nv))
        cols = np.r_[np.arange(self.vadr, self.vadr + 6), self.fv]
        for g in clear["geoms"]:
            best, pt = np.inf, None
            for o in clear["obj_geoms"]:
                dist = mujoco.mj_geomDistance(m, d, g, o, clear["margin"] + 0.02, fromto)
                if dist < best:
                    best, pt = dist, fromto[:3].copy()
            if best >= clear["margin"] or pt is None:
                continue
            c, a = clear["center"], clear["axis"]
            radial = (pt - c) - np.dot(pt - c, a) * a
            n = radial / max(np.linalg.norm(radial), 1e-9)
            mujoco.mj_jac(m, d, jp, None, pt, int(m.geom_bodyid[g]))
            rows_J.append(clear["weight"] * (n @ jp[:, cols])[None])
            rows_r.append(clear["weight"] * np.array([clear["margin"] - best]))
        return rows_r, rows_J

    def solve_fingers(self, target, pos, quat, q, iters=15, w_tip=2.0, damp=1e-3, rows=None):
        """Finger-only Gauss-Newton with the wrist pose fixed (used online after a wrist correction)."""
        W = np.ones(21)
        W[TIP_ROWS] = w_tip
        W[0] = 0.0
        if rows is not None:
            mask = np.zeros(21)
            mask[rows] = 1
            W = W * mask
        w = np.repeat(np.sqrt(W), 3)
        q = q.copy()
        for _ in range(iters):
            x = self.fk(pos, quat, q)
            r = (target - x).reshape(-1) * w
            J = (self.jac() * w[:, None])[:, 6:]
            dq = np.linalg.solve(J.T @ J + damp * np.eye(J.shape[1]), J.T @ r)
            q = np.clip(q + dq, self.lo, self.hi)
            if np.abs(dq).max() < 1e-5:
                break
        return q

    def solve(self, target, pos, quat, q, iters=30, w_tip=2.0, damp=1e-4, rot_prior=None, w_rot=0.02, clear=None):
        """Damped Gauss-Newton on the 21 keypoints; free-joint velocity is in the local frame (MuJoCo)."""
        W = np.ones(21)
        W[TIP_ROWS] = w_tip
        W[0] = 3.0
        w = np.repeat(np.sqrt(W), 3)
        pos, quat, q = pos.copy(), quat.copy(), q.copy()
        for _ in range(iters):
            x = self.fk(pos, quat, q)
            r = (target - x).reshape(-1) * w
            J = self.jac() * w[:, None]
            rows_r, rows_J = [r], [J]
            if rot_prior is not None:  # keep the wrist orientation near the MANO-derived one
                R = Rotation.from_quat(quat, scalar_first=True)
                e = (R.inv() * rot_prior).as_rotvec()  # local frame error
                Jr = np.zeros((3, J.shape[1]))
                Jr[:, 3:6] = np.eye(3)
                rows_r.append(w_rot * e)
                rows_J.append(w_rot * Jr)
            if clear is not None:
                cr, cJ = self.clearance_rows(clear, J.shape[1])
                rows_r += cr
                rows_J += cJ
            rr, JJ = np.concatenate(rows_r), np.vstack(rows_J)
            H = JJ.T @ JJ + damp * np.eye(JJ.shape[1])
            dx = np.linalg.solve(H, JJ.T @ rr)
            pos = pos + dx[:3]
            R = Rotation.from_quat(quat, scalar_first=True) * Rotation.from_rotvec(dx[3:6])
            quat = R.as_quat(scalar_first=True)
            q = np.clip(q + dx[6:], self.lo, self.hi)
            if np.abs(dx).max() < 1e-6:
                break
        x = self.fk(pos, quat, q)
        return pos, quat, q, x


def mano_wrist_rotation(side, mano_quat0):
    """Wrist measurement frame rotation that corresponds to the MANO wrist rotation."""
    Rm = Rotation.from_quat(mano_quat0, scalar_first=True).as_matrix()
    return Rotation.from_matrix(Rm @ MANO_AXES[side].T)


SQUEEZE_ROWS = [3, 4, 7, 8, 11, 12, 15, 16, 19, 20]  # distal keypoints that press on a held object


def squeeze_targets(targets, part_pos, part_quat, weight, delta, radius, axis_index=2, finger_scale=None):
    """Grasp-closure targets: move distal keypoints near a held object radially relative to its axis.

    The object's local axis `axis_index` is treated as its symmetry axis; keypoints within `radius` of the
    axis are moved toward it by `delta * weight[t]` (a negative weight opens the hand away from it), so the
    position servos press the fingers on the surface while held, and keep clear of it during the approach.
    """
    out = targets.copy()
    names = ("thumb", "thumb", "index", "index", "middle", "middle", "ring", "ring", "pinky", "pinky")
    scale_rows = np.array([(finger_scale or {}).get(n, 1.0) for n in names])
    for t in range(len(targets)):
        if weight[t] == 0:
            continue
        R = Rotation.from_quat(part_quat[t], scalar_first=True)
        local = R.inv().apply(targets[t, SQUEEZE_ROWS] - part_pos[t])
        radial = local.copy()
        radial[:, axis_index] = 0
        r = np.linalg.norm(radial, axis=1)
        near = r < radius
        scale = np.where(near, np.maximum(r - delta * scale_rows * weight[t], 0.0) / np.maximum(r, 1e-9), 1.0)
        local = local - radial + radial * scale[:, None]
        out[t, SQUEEZE_ROWS] = R.apply(local) + part_pos[t]
    return out


def retarget(model, demo, side, finger_joints, squeeze=None, clearance=None):
    ik = HandIK(model, side, finger_joints)
    h = demo.hands[side]
    targets = np.asarray(h.joints_m)[:, MANO_KEYPOINT_INDICES]
    raw = targets
    if squeeze is not None:
        targets = squeeze_targets(targets, **squeeze)
    T = len(targets)
    pos = targets[0, 0].copy()
    rot0 = mano_wrist_rotation(side, h.mano_quat[0, 0])
    quat = rot0.as_quat(scalar_first=True)
    q = np.clip(np.zeros(len(finger_joints)), ik.lo, ik.hi)
    P, Q, F, err, tip = np.zeros((T, 3)), np.zeros((T, 4)), np.zeros((T, len(finger_joints))), np.zeros(T), np.zeros(T)
    for t in range(T):
        prior = mano_wrist_rotation(side, h.mano_quat[t, 0])
        if t == 0:
            quat = prior.as_quat(scalar_first=True)
        clear = None
        if clearance is not None:
            ppos, pquat = clearance["part_pos"][t], clearance["part_quat"][t]
            ik.set_object(clearance["joint"], ppos, pquat)
            axis = Rotation.from_quat(pquat, scalar_first=True).as_matrix()[:, clearance["axis_index"]]
            if np.linalg.norm(targets[t, 0] - ppos) < clearance["active_radius"]:
                geoms = clearance["geoms"] + (clearance["approach_geoms"] if clearance["approach"][t] else [])
                clear = dict(geoms=geoms, obj_geoms=clearance["obj_geoms"], center=ppos, axis=axis,
                             margin=clearance["margin"], weight=clearance["weight"])
        pos, quat, q, x = ik.solve(targets[t], pos, quat, q, iters=200 if t == 0 else 30, rot_prior=prior, clear=clear)
        dist = np.linalg.norm(x - raw[t], axis=1)
        P[t], Q[t], F[t], err[t], tip[t] = pos, quat, q, dist.mean(), dist[TIP_ROWS].mean()
    return dict(pos=P, quat=Q, q=F, kp_err=err, tip_err=tip, targets=targets, raw=raw)
