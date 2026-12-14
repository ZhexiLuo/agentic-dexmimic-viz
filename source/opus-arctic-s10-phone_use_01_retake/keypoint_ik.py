"""Keypoint inverse kinematics: fit the free wrist pose and the 22 finger joints of each Sharpa Wave hand to the
21 scored human hand keypoints (wrist + 4 points per finger) of the benchmark reference, frame by frame.

Damped least squares (Levenberg-Marquardt) on the MuJoCo forward kinematics of the task scene, warm-started from
the previous frame, with joint limits clamped and fingertips weighted more heavily than the other keypoints.
"""

import numpy as np
import mujoco

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
KEYPOINT_BODIES = {
    "thumb": ["MC", "PP", "DP", "fingertip"],
    "index": ["PP", "MP", "DP", "fingertip"],
    "middle": ["PP", "MP", "DP", "fingertip"],
    "ring": ["PP", "MP", "DP", "fingertip"],
    "pinky": ["PP", "MP", "DP", "fingertip"],
}
TIP_INDICES = (4, 8, 12, 16, 20)


def keypoint_body_names(side):
    names = [f"{side}_hand_C_MC"]
    for finger in FINGERS:
        names += [f"{side}_{finger}_{part}" for part in KEYPOINT_BODIES[finger]]
    return names


class HandIK:
    """IK for one hand on a shared MuJoCo model (object and other hand are ignored)."""

    def __init__(self, model, side, finger_joint_names, tip_weight=3.0, wrist_weight=2.0):
        self.model, self.side = model, side
        self.data = mujoco.MjData(model)
        self.bodies = [model.body(n).id for n in keypoint_body_names(side)]
        wrist = model.joint(f"{side}_wrist_joint")
        self.wq, self.wv = int(wrist.qposadr[0]), int(wrist.dofadr[0])
        self.fq = np.array([model.joint(n).qposadr[0] for n in finger_joint_names])
        self.fv = np.array([model.joint(n).dofadr[0] for n in finger_joint_names])
        self.lo = np.array([model.joint(n).range[0] for n in finger_joint_names])
        self.hi = np.array([model.joint(n).range[1] for n in finger_joint_names])
        self.dofs = np.concatenate([np.arange(self.wv, self.wv + 6), self.fv])
        w = np.ones(21)
        w[list(TIP_INDICES)] = tip_weight
        w[0] = wrist_weight
        self.w = np.repeat(w, 3)

    def keypoints(self, qpos):
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.xpos[self.bodies].copy()

    def solve(self, qpos, target, iters=30, damping=1e-4, reg=None, reg_weight=0.0, fix_wrist=False):
        """Return qpos with this hand fitted to target (21, 3); other entries of qpos are kept."""
        m, d = self.model, self.data
        q = qpos.copy()
        jacp = np.zeros((3, m.nv))
        for _ in range(iters):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            err = (target - d.xpos[self.bodies]).reshape(-1)
            J = np.zeros((63, len(self.dofs)))
            for i, b in enumerate(self.bodies):
                mujoco.mj_jac(m, d, jacp, None, d.xpos[b], b)
                J[3 * i:3 * i + 3] = jacp[:, self.dofs]
            if fix_wrist:
                J[:, :6] = 0.0
            Jw = J * self.w[:, None]
            H = Jw.T @ J + damping * np.eye(len(self.dofs))
            g = Jw.T @ err
            if reg is not None and reg_weight > 0:
                dq_reg = np.zeros(len(self.dofs))
                dq_reg[6:] = reg[self.fq] - q[self.fq]
                H[6:, 6:] += reg_weight * np.eye(len(self.dofs) - 6)
                g += reg_weight * dq_reg
            dq = np.linalg.solve(H, g)
            full = np.zeros(m.nv)
            full[self.dofs] = dq
            mujoco.mj_integratePos(m, q, full, 1.0)
            q[self.fq] = np.clip(q[self.fq], self.lo, self.hi)
            if np.abs(dq).max() < 1e-6:
                break
        return q


def solve_trajectory(model, sides, finger_joints, targets, init_qpos, iters_first=200, iters=25):
    """targets: {side: (T, 21, 3)}. Returns qpos trajectory (T, nq) and per-frame errors {side: (T, 21)}."""
    T = len(next(iter(targets.values())))
    iks = {s: HandIK(model, s, finger_joints[s]) for s in sides}
    q = init_qpos.copy()
    out = np.zeros((T, model.nq))
    errs = {s: np.zeros((T, 21)) for s in sides}
    for t in range(T):
        for s in sides:
            if t == 0:
                # Start from the wrist placed at the reference wrist.
                q[iks[s].wq:iks[s].wq + 3] = targets[s][0, 0]
            prev = q.copy()
            q = iks[s].solve(q, targets[s][t], iters=iters_first if t == 0 else iters, reg=prev, reg_weight=1e-3)
            errs[s][t] = np.linalg.norm(iks[s].keypoints(q) - targets[s][t], axis=1)
        out[t] = q
    return out, errs
