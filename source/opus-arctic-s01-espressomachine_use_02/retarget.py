"""Offline keypoint IK: MANO-21 human keypoints -> Sharpa Wave wrist pose + 22 finger joints, per frame.

Damped least squares on MuJoCo point Jacobians of the scene model (same bodies the benchmark scores), warm-started
from the previous frame, with a small posture/smoothness regulariser.
"""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

# MANO stores wrist, index, middle, pinky, ring, thumb joints then 5 tips -> wrist, thumb..pinky (base->tip)
MANO_IDX = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
FINGER_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
MANO_AXES = {"right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
             "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)}
# keypoint weights: wrist, then per finger base->tip; tips weighted most (3 cm fingertip limit)
WEIGHTS = np.array([1.0] + [0.7, 0.9, 1.2, 3.5] * 5)


class HandIK:
    def __init__(self, model, side):
        self.m = model
        self.d = mujoco.MjData(model)
        self.side = side
        self.wrist_body = model.body(f"{side}_hand_C_MC").id
        self.bodies = [self.wrist_body] + [model.body(f"{side}_{b}").id for f in FINGER_BODIES.values() for b in f]
        self.free = model.joint(f"{side}_wrist_joint")
        self.qa = int(self.free.qposadr[0]); self.va = int(self.free.dofadr[0])
        names = [model.joint(j).name for j in range(model.njnt)]
        self.finger_joints = [j for j in range(model.njnt) if names[j].startswith(side + "_") and model.jnt_type[j] == 3]
        self.fq = np.array([model.jnt_qposadr[j] for j in self.finger_joints])
        self.fv = np.array([model.jnt_dofadr[j] for j in self.finger_joints])
        self.lo = model.jnt_range[self.finger_joints, 0]; self.hi = model.jnt_range[self.finger_joints, 1]
        self.dofs = np.concatenate([np.arange(self.va, self.va + 6), self.fv])
        # carriage -> hand C_MC fixed offset (identity in this robot, but computed generally)
        self.carriage = model.body(f"{side}_wrist_carriage").id

    def set(self, wrist_pos, wrist_quat, fingers):
        self.d.qpos[self.qa:self.qa + 3] = wrist_pos
        self.d.qpos[self.qa + 3:self.qa + 7] = wrist_quat
        self.d.qpos[self.fq] = fingers
        mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d)

    def points(self):
        return self.d.xpos[self.bodies].copy()

    def solve(self, target, x0, iters=30, reg_prev=None, lam=1e-4):
        pos, quat, fing = x0
        self.set(pos, quat, fing)
        jacp = np.zeros((3, self.m.nv))
        for it in range(iters):
            P = self.points()
            err = (target - P) * WEIGHTS[:, None]
            J = np.zeros((63, len(self.dofs)))
            for k, b in enumerate(self.bodies):
                mujoco.mj_jacBody(self.m, self.d, jacp, None, b)
                J[3 * k:3 * k + 3] = jacp[:, self.dofs] * WEIGHTS[k]
            e = err.reshape(-1)
            # regularise toward previous solution (smoothness)
            H = J.T @ J + lam * np.eye(len(self.dofs))
            g = J.T @ e
            if reg_prev is not None:
                w = 0.02
                H[6:, 6:] += w * np.eye(len(self.fq))
                g[6:] += w * (reg_prev - self.d.qpos[self.fq])
            dq = np.linalg.solve(H, g)
            qvel = np.zeros(self.m.nv)
            qvel[self.dofs] = dq
            q = self.d.qpos.copy()
            mujoco.mj_integratePos(self.m, q, qvel, 1.0)
            q[self.fq] = np.clip(q[self.fq], self.lo, self.hi)
            self.d.qpos[:] = q
            mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d)
            if np.abs(dq).max() < 1e-5:
                break
        return (self.d.qpos[self.qa:self.qa + 3].copy(), self.d.qpos[self.qa + 3:self.qa + 7].copy(),
                self.d.qpos[self.fq].copy())


def retarget_demo(model, demo, sides):
    """Returns {side: dict(pos (T,3), quat (T,4) wxyz, fingers (T,22), err (T,21))} for the wrist carriage."""
    out = {}
    for side in sides:
        ik = HandIK(model, side)
        J = np.asarray(demo.hands[side].joints_m)[:, MANO_IDX]
        mq = np.asarray(demo.arrays[f"{side}_mano_quat"])
        mq = mq[:, 0] if mq.ndim == 3 else mq
        Tn = len(J)
        P = np.zeros((Tn, 3)); Q = np.zeros((Tn, 4)); F = np.zeros((Tn, len(ik.fq))); E = np.zeros((Tn, 21))
        fing = np.clip(np.full(len(ik.fq), 0.2), ik.lo, ik.hi)
        prev = None
        for f in range(Tn):
            # wrist orientation guess from the bench MANO<->wrist correspondence
            Rm = R.from_quat(mq[f][[1, 2, 3, 0]]).as_matrix()
            Rw = Rm @ MANO_AXES[side].T
            qg = R.from_matrix(Rw).as_quat()[[3, 0, 1, 2]]
            if prev is None:
                x0 = (J[f, 0], qg, fing)
                p, q, fi = ik.solve(J[f], x0, iters=400)
                for _ in range(3):
                    p, q, fi = ik.solve(J[f], (p, q, fi), iters=400, lam=1e-6)
            else:
                p, q, fi = ik.solve(J[f], prev, iters=25, reg_prev=prev[2])
            if q[0] < 0:
                q = -q
            if f and np.dot(q, Q[f - 1]) < 0:
                q = -q
            prev = (p, q, fi)
            P[f], Q[f], F[f] = p, q, fi
            E[f] = np.linalg.norm(ik.points() - J[f], axis=1)
        # backward pass over the opening frames to escape the poor frame-0 initial guess
        for f in reversed(range(0, 15)):
            x = (P[f + 1], Q[f + 1], F[f + 1])
            p, q, fi = ik.solve(J[f], x, iters=60, reg_prev=F[f + 1])
            if np.dot(q, Q[f + 1]) < 0:
                q = -q
            P[f], Q[f], F[f] = p, q, fi
            E[f] = np.linalg.norm(ik.points() - J[f], axis=1)
        out[side] = {"pos": P, "quat": Q, "fingers": F, "err": E,
                     "finger_names": [model.joint(j).name for j in ik.finger_joints]}
    return out
