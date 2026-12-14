"""Keypoint IK retargeting of the MANO reference onto the Sharpa Wave hands (kinematic, per frame).

For every 30 Hz reference frame and each hand, a damped least-squares IK over the free wrist (6 DoF) and the 22
finger joints minimises the distance of the bench's 21 robot keypoints (wrist frame + finger body origins) to the
MANO keypoints (same correspondence as the benchmark), with an extra weight on the fingertips and a soft prior that
keeps the wrist orientation at the MANO wrist orientation mapped through the benchmark's axis permutation.
"""
import numpy as np
import mujoco

MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
KEYPOINT_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
MANO_AXES = {"right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
             "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)}
TIP_COLUMNS = (4, 8, 12, 16, 20)


def quat_to_mat(q):
    m = np.empty(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def mat_to_quat(m):
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.asarray(m, float).reshape(9))
    return q / np.linalg.norm(q)


class HandIK:
    def __init__(self, model, side, finger_joints, wrist_body):
        self.m, self.side = model, side
        self.d = mujoco.MjData(model)
        self.bodies = [model.body(wrist_body).id] + [model.body(f"{side}_{b}").id
                                                    for f in FINGERS for b in KEYPOINT_BODIES[f]]
        j = model.joint(f"{side}_wrist_joint")
        self.qadr, self.vadr = int(j.qposadr[0]), int(j.dofadr[0])
        self.fq = np.array([int(model.joint(n).qposadr[0]) for n in finger_joints])
        self.fv = np.array([int(model.joint(n).dofadr[0]) for n in finger_joints])
        self.lo = model.jnt_range[[model.joint(n).id for n in finger_joints], 0]
        self.hi = model.jnt_range[[model.joint(n).id for n in finger_joints], 1]
        self.dofs = np.concatenate([np.arange(self.vadr, self.vadr + 6), self.fv])
        self.wrist_body = model.body(wrist_body).id
        # DIP follows PIP (tendon-like coupling prior), thumb IP follows MCP_FE
        idx = {n.split("_", 1)[1]: i for i, n in enumerate(finger_joints)}
        self.couple = [(idx[f"{f}_DIP"], idx[f"{f}_PIP"], 0.8) for f in ("index", "middle", "ring", "pinky")]

    def solve(self, qpos, target, wrist_R, iters=60, tip_w=2.0, rot_w=0.03, reg=1e-3, prior=None, prior_w=0.0, couple_w=0.05):
        """qpos: full model qpos (warm start, modified in place). target: (21, 3). Returns qpos."""
        m, d = self.m, self.d
        w = np.ones(21)
        w[list(TIP_COLUMNS)] = tip_w
        w[0] = 2.0
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        for _ in range(iters):
            d.qpos[:] = qpos
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rows, errs = [], []
            for k, b in enumerate(self.bodies):
                mujoco.mj_jacBody(m, d, jacp, None, b)
                rows.append(w[k] * jacp[:, self.dofs])
                errs.append(w[k] * (target[k] - d.xpos[b]))
            # wrist orientation prior
            R = d.xmat[self.wrist_body].reshape(3, 3)
            dR = wrist_R @ R.T
            e = np.empty(3)
            mujoco.mju_quat2Vel(e, mat_to_quat(dR), 1.0)
            mujoco.mj_jacBody(m, d, None, jacr, self.wrist_body)
            rows.append(rot_w * jacr[:, self.dofs])
            errs.append(rot_w * e)
            for a, b, r in self.couple:
                row = np.zeros(len(self.dofs))
                row[6 + a], row[6 + b] = couple_w, -couple_w * r
                rows.append(row[None])
                errs.append(np.array([-couple_w * (qpos[self.fq[a]] - r * qpos[self.fq[b]])]))
            if prior is not None and prior_w > 0:
                J = np.zeros((len(self.fq), len(self.dofs)))
                J[:, 6:] = np.eye(len(self.fq)) * prior_w
                rows.append(J)
                errs.append(prior_w * (prior - qpos[self.fq]))
            J = np.vstack(rows)
            err = np.concatenate(errs)
            dq = np.linalg.solve(J.T @ J + reg * np.eye(J.shape[1]), J.T @ err)
            dq = np.clip(dq, -0.2, 0.2)
            v = np.zeros(m.nv)
            v[self.dofs] = dq
            mujoco.mj_integratePos(m, qpos, v, 1.0)
            qpos[self.fq] = np.clip(qpos[self.fq], self.lo, self.hi)
            if np.linalg.norm(dq) < 1e-5:
                break
        return qpos

    def keypoints(self, qpos):
        self.d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.bodies].copy()


def retarget(task, model, sides, n_frames=None):
    """Return dict side -> {wrist (T,7), fingers (T,22), keypoints (T,21,3), target (T,21,3)}."""
    demo = task.demo
    sem = task.robot.semantics
    T = len(demo.time_s) if n_frames is None else n_frames
    out = {}
    qpos = model.qpos0.copy()
    for side in sides:
        hand = sem["hands"][side]
        ik = HandIK(model, side, hand["fingers"]["joints"], hand["wrist_body"])
        target = np.asarray(demo.hands[side].joints_m)[:, MANO_KEYPOINT_INDICES]
        mano_q = np.asarray(demo.hands[side].mano_quat)[:, 0]
        wrists, fingers, kps = [], [], []
        q = qpos.copy()
        R0 = quat_to_mat(mano_q[0]) @ MANO_AXES[side].T
        q[ik.qadr:ik.qadr + 3] = target[0, 0]
        q[ik.qadr + 3:ik.qadr + 7] = mat_to_quat(R0)
        q[ik.fq] = np.clip(0.0, ik.lo, ik.hi)
        for t in range(T):
            R = quat_to_mat(mano_q[t]) @ MANO_AXES[side].T
            q = ik.solve(q, target[t], R, iters=200 if t == 0 else 40, tip_w=3.0, prior=q[ik.fq].copy() if t else None, prior_w=0.02)
            wrists.append(q[ik.qadr:ik.qadr + 7].copy())
            fingers.append(q[ik.fq].copy())
            kps.append(ik.keypoints(q))
        out[side] = dict(wrist=np.array(wrists), fingers=np.array(fingers), keypoints=np.array(kps),
                         target=target[:T])
    return out
