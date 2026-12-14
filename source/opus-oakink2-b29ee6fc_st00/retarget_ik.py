"""Keypoint IK retargeting of both MANO hands to the Sharpa Wave robot hands.

For every 30 Hz reference frame, solve a damped least-squares problem over the free wrist pose (6 DoF) and the
22 finger joints of each hand so that the robot keypoints (wrist frame origin + 20 finger body origins, as used by
the benchmark scoring) match the reference human keypoints. Fingertip keypoints get extra weight. Each frame is
warm-started from the previous solution, which gives a temporally smooth plan.
"""

import numpy as np
import mujoco

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
KP_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def mat_to_quat(m):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(m, dtype=float).reshape(9))
    return q


def quat_to_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, dtype=float))
    return m.reshape(3, 3)


class HandIK:
    """Kinematic IK for one hand of the robot inside the task scene model."""

    def __init__(self, model, side, finger_joint_names, wrist_body):
        self.m = model
        self.d = mujoco.MjData(model)
        self.side = side
        self.wrist_body = model.body(wrist_body).id
        fj = model.joint(f"{side}_wrist_joint")
        self.free_qadr = fj.qposadr[0]
        self.free_dadr = fj.dofadr[0]
        self.fjoints = [model.joint(n) for n in finger_joint_names]
        self.f_qadr = np.array([j.qposadr[0] for j in self.fjoints])
        self.f_dadr = np.array([j.dofadr[0] for j in self.fjoints])
        self.lo = np.array([model.jnt_range[j.id][0] for j in self.fjoints])
        self.hi = np.array([model.jnt_range[j.id][1] for j in self.fjoints])
        self.kp_bodies = [model.body(f"{side}_{b}").id for f in FINGERS for b in KP_BODIES[f]]
        self.dofs = np.concatenate([np.arange(self.free_dadr, self.free_dadr + 6), self.f_dadr])

    def keypoints(self, qpos):
        self.d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, self.d)
        return np.vstack([self.d.xpos[self.wrist_body][None], self.d.xpos[self.kp_bodies]])

    def solve(self, qpos, target, weights, iters=30, damping=1e-4, finger_reg=None, finger_rest=None,
              fixed=None, extra=None, avoid=None, attached=None):
        """Damped least squares on wrist pose + fingers. qpos is modified in place and returned.

        fixed: boolean mask over the finger joints that stay at their current value.
        extra: (local_points (N,3) in the wrist body frame, world targets (N,3), weight) -- virtual points rigidly
               attached to the hand, e.g. points of a held object.
        avoid: (geom pairs [(hand_geom, other_geom)], gap, weight) -- keep a clearance from other bodies.
        attached: (object body id, object qpos address, grasp pos (3,), grasp rot (3,3)) -- an object rigidly held
                  by this hand; its pose follows the wrist and its geoms may appear in avoid pairs.
        """
        m, d = self.m, self.d
        bodies = [self.wrist_body] + self.kp_bodies
        jacp = np.zeros((3, m.nv))
        w = np.repeat(np.sqrt(weights), 3)
        dofs = self.dofs if fixed is None else np.concatenate([self.dofs[:6], self.f_dadr[~np.asarray(fixed)]])
        free_f = np.arange(len(self.f_qadr)) if fixed is None else np.where(~np.asarray(fixed))[0]
        nd = len(dofs)
        for _ in range(iters):
            if attached is not None:
                ob, oadr, gp, gR = attached
                Rw = quat_to_mat(qpos[self.free_qadr + 3:self.free_qadr + 7])
                qpos[oadr:oadr + 3] = qpos[self.free_qadr:self.free_qadr + 3] + Rw @ gp
                qpos[oadr + 3:oadr + 7] = mat_to_quat(Rw @ gR)
            d.qpos[:] = qpos
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            err = (target - np.vstack([d.xpos[b] for b in bodies])).reshape(-1)
            J = np.zeros((len(bodies) * 3, nd))
            for i, b in enumerate(bodies):
                mujoco.mj_jacBody(m, d, jacp, None, b)
                J[3 * i:3 * i + 3] = jacp[:, dofs]
            rows_J = [J * w[:, None]]
            rows_e = [err * w]
            if extra is not None:
                local, tgt, ew = extra
                R = d.xmat[self.wrist_body].reshape(3, 3)
                pts = d.xpos[self.wrist_body] + local @ R.T
                Je = np.zeros((len(pts) * 3, nd))
                for i, p in enumerate(pts):
                    mujoco.mj_jac(m, d, jacp, None, p, self.wrist_body)
                    Je[3 * i:3 * i + 3] = jacp[:, dofs]
                rows_J.append(Je * np.sqrt(ew))
                rows_e.append((tgt - pts).reshape(-1) * np.sqrt(ew))
            if avoid is not None:
                pairs, gap, aw = avoid
                fromto = np.zeros(6)
                for g1, g2 in pairs:
                    dist = mujoco.mj_geomDistance(m, d, g1, g2, gap + 0.01, fromto)
                    if dist >= gap:
                        continue
                    p1, p2 = fromto[:3].copy(), fromto[3:].copy()
                    n = p2 - p1
                    nn = np.linalg.norm(n)
                    if nn < 1e-9:
                        continue
                    n = n / nn
                    if dist < 0:
                        n = -n  # penetrating: fromto points inward
                    jb = m.geom_bodyid[g1]
                    if attached is not None and jb == attached[0]:
                        jb = self.wrist_body
                    mujoco.mj_jac(m, d, jacp, None, p1, jb)
                    # moving the hand point by dp changes the distance by -n . dp
                    rows_J.append(-(n @ jacp[:, dofs])[None] * np.sqrt(aw))
                    rows_e.append(np.array([gap - dist]) * np.sqrt(aw))
            Jw = np.vstack(rows_J)
            ew_ = np.concatenate(rows_e)
            H = Jw.T @ Jw + damping * np.eye(nd)
            g = Jw.T @ ew_
            if finger_reg is not None and finger_rest is not None:
                fq = qpos[self.f_qadr[free_f]]
                H[6:, 6:] += finger_reg * np.eye(len(free_f))
                g[6:] += finger_reg * (finger_rest[free_f] - fq)
            dq = np.linalg.solve(H, g)
            v = np.zeros(m.nv)
            v[dofs] = dq
            mujoco.mj_integratePos(m, qpos, v, 1.0)
            qpos[self.f_qadr] = np.clip(qpos[self.f_qadr], self.lo, self.hi)
            if np.linalg.norm(dq) < 1e-6:
                break
        return qpos

    def wrist_pose(self, qpos):
        return qpos[self.free_qadr:self.free_qadr + 7].copy()

    def fingers(self, qpos):
        return qpos[self.f_qadr].copy()


def human_wrist_pose(pos, wxyz, mano_axes):
    """Robot wrist frame pose matching the MANO wrist (R_mano = R_wrist @ A  ->  R_wrist = R_mano @ A^T)."""
    R = quat_to_mat(wxyz) @ np.asarray(mano_axes).T
    return np.concatenate([pos, mat_to_quat(R)])


def retarget(model, semantics, reference, mano_axes, sides, tip_weight=3.0, log=print):
    """Return {side: (wrist_poses (T,7), finger_q (T,22))} for the reference keypoints (T,21,3)."""
    out = {}
    T = reference[f"hand_{sides[0]}_keypoints_m"].shape[0]
    qpos = model.qpos0.copy()
    for side in sides:
        hand = semantics["hands"][side]
        ik = HandIK(model, side, hand["fingers"]["joints"], hand["wrist_body"])
        target = reference[f"hand_{side}_keypoints_m"]
        wpos = reference[f"human_{side}_wrist_position_m"]
        wq = reference[f"human_{side}_wrist_wxyz"]
        weights = np.ones(21)
        weights[[4, 8, 12, 16, 20]] = tip_weight
        weights[0] = 2.0
        rest = np.clip(np.zeros(len(ik.f_qadr)), ik.lo, ik.hi)
        q = qpos.copy()
        q[ik.free_qadr:ik.free_qadr + 7] = human_wrist_pose(wpos[0], wq[0], mano_axes[side])
        q[ik.f_qadr] = rest + 0.2 * (ik.hi - rest)
        q[ik.f_qadr] = np.clip(q[ik.f_qadr], ik.lo, ik.hi)
        W = np.zeros((T, 7))
        F = np.zeros((T, len(ik.f_qadr)))
        errs = []
        for t in range(T):
            iters = 200 if t == 0 else 25
            ik.solve(q, target[t], weights, iters=iters, finger_reg=1e-4, finger_rest=rest)
            W[t] = ik.wrist_pose(q)
            F[t] = ik.fingers(q)
            kp = ik.keypoints(q)
            e = np.linalg.norm(kp - target[t], axis=1)
            errs.append((e.mean(), e[[4, 8, 12, 16, 20]].mean()))
        errs = np.array(errs)
        log(f"[ik] {side}: keypoint mean {errs[:, 0].mean()*100:.2f} cm (max {errs[:, 0].max()*100:.2f}), "
            f"tip mean {errs[:, 1].mean()*100:.2f} cm (max {errs[:, 1].max()*100:.2f})")
        out[side] = (W, F)
    return out
