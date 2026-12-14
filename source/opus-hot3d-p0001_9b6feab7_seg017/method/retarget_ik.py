"""Keypoint retargeting IK for the bimanual Sharpa Wave free-wrist robot.

For every reference frame, solve the free wrist pose (6 DoF) and the 22 finger joints of each hand so that the
robot's 21 tracking points (wrist frame origin + 20 finger body origins, the benchmark correspondence) match the
human MANO-21 keypoints. Damped least squares with MuJoCo Jacobians, joint limits by clipping, warm started from
the previous frame, plus a small temporal-smoothness / rest-pose regulariser.
"""

import numpy as np
import mujoco

FINGER_KEYPOINT_BODIES = [
    "thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip",
    "index_PP", "index_MP", "index_DP", "index_fingertip",
    "middle_PP", "middle_MP", "middle_DP", "middle_fingertip",
    "ring_PP", "ring_MP", "ring_DP", "ring_fingertip",
    "pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip",
]
TIP_IDX = [4, 8, 12, 16, 20]


class HandModel:
    def __init__(self, model, side, finger_joints):
        self.m = model
        self.side = side
        self.wrist_body = model.body(f"{side}_hand_C_MC").id
        self.wrist_joint = model.joint(f"{side}_wrist_joint")
        self.qadr_wrist = int(self.wrist_joint.qposadr[0])
        self.dadr_wrist = int(self.wrist_joint.dofadr[0])
        self.fj = [model.joint(n) for n in finger_joints]
        self.qadr_f = np.array([int(j.qposadr[0]) for j in self.fj])
        self.dadr_f = np.array([int(j.dofadr[0]) for j in self.fj])
        self.lo = np.array([model.jnt_range[j.id][0] for j in self.fj])
        self.hi = np.array([model.jnt_range[j.id][1] for j in self.fj])
        self.bodies = [self.wrist_body] + [model.body(f"{side}_{b}").id for b in FINGER_KEYPOINT_BODIES]
        self.dofs = np.concatenate([np.arange(self.dadr_wrist, self.dadr_wrist + 6), self.dadr_f])

    def points(self, d):
        return d.xpos[self.bodies].copy()

    def jac(self, d):
        J = np.zeros((len(self.bodies) * 3, len(self.dofs)))
        jp = np.zeros((3, self.m.nv))
        for k, b in enumerate(self.bodies):
            mujoco.mj_jacBody(self.m, d, jp, None, b)
            J[3 * k:3 * k + 3] = jp[:, self.dofs]
        return J


def solve_sequence(model, hands, targets, iters=60, first_iters=400, damping=1e-3, w_tip=2.0,
                   reg_prev=0.02, init_q=None, log=None):
    """targets: {side: (T,21,3)}. Returns qpos sequence (T, nq)."""
    d = mujoco.MjData(model)
    if init_q is not None:
        d.qpos[:] = init_q
    T = len(next(iter(targets.values())))
    out = np.zeros((T, model.nq))
    weights = np.ones(21)
    weights[TIP_IDX] = w_tip
    weights[0] = 2.0
    W = np.repeat(weights, 3)
    for t in range(T):
        n_it = first_iters if t == 0 else iters
        for h in hands:
            tgt = targets[h.side][t]
            if t == 0 and init_q is None:
                # initialise the wrist at the reference wrist position
                d.qpos[h.qadr_wrist:h.qadr_wrist + 3] = tgt[0]
            prev = d.qpos.copy()
            lam = damping
            for it in range(n_it):
                mujoco.mj_kinematics(model, d)
                mujoco.mj_comPos(model, d)
                e = (tgt - h.points(d)).ravel()
                J = h.jac(d)
                Jw = J * W[:, None]
                ew = e * W
                n = J.shape[1]
                reg = np.full(n, reg_prev if t > 0 else 1e-4)
                reg[:3] *= 0.1
                A = Jw.T @ Jw + np.diag(reg + lam)
                # pull toward previous solution (temporal smoothness) for fingers only
                dq_prev = np.zeros(n)
                if t > 0:
                    dq_prev[6:] = prev[h.qadr_f] - d.qpos[h.qadr_f]
                b = Jw.T @ ew + reg * dq_prev
                dq = np.linalg.solve(A, b)
                step = np.zeros(model.nv)
                step[h.dofs] = dq
                mujoco.mj_integratePos(model, d.qpos, step, 1.0)
                d.qpos[h.qadr_f] = np.clip(d.qpos[h.qadr_f], h.lo, h.hi)
                if np.linalg.norm(dq) < 1e-6:
                    break
        mujoco.mj_kinematics(model, d)
        out[t] = d.qpos
        if log is not None and t % 30 == 0:
            errs = []
            for h in hands:
                dist = np.linalg.norm(h.points(d) - targets[h.side][t], axis=1)
                errs.append(f"{h.side} kp {dist.mean()*100:.2f}cm tip {dist[TIP_IDX].mean()*100:.2f}cm")
            log(f"frame {t}: " + "; ".join(errs))
    return out


def keypoint_errors(model, hands, qseq, targets):
    d = mujoco.MjData(model)
    res = {h.side: np.zeros((len(qseq), 2)) for h in hands}
    for t, q in enumerate(qseq):
        d.qpos[:] = q
        mujoco.mj_kinematics(model, d)
        for h in hands:
            dist = np.linalg.norm(h.points(d) - targets[h.side][t], axis=1)
            res[h.side][t] = dist.mean(), dist[TIP_IDX].mean()
    return res
