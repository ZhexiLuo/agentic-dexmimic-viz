"""Kinematic retargeting of the MANO reference onto the Sharpa Wave hands (per-frame damped least-squares IK).

For each 30 Hz reference frame and each participating hand, the wrist pose (free joint of the wrist carriage)
and the 22 finger joints are solved so that the 21 robot keypoints used by the benchmark (wrist measurement frame
origin + 4 body origins per finger) match the reordered MANO-21 joints. The solve is warm-started from the previous
frame and regularized towards the MANO wrist pose and the previous solution, which keeps the plan smooth.
"""

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

# MANO stores wrist, index, middle, pinky, ring, thumb joints, then five tips (thumb..little); bench reorders it
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
KEYPOINT_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
FINGER_ORDER = ("thumb", "index", "middle", "ring", "pinky")
# Columns: MANO x, y, z axes expressed in the robot wrist measurement frame (bench correspondence.yaml)
MANO_AXES_IN_WRIST = {
    "right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
    "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float),
}


def keypoint_body_names(side):
    names = [f"{side}_hand_C_MC"]
    for finger in FINGER_ORDER:
        names += [f"{side}_{b}" for b in KEYPOINT_BODIES[finger]]
    return names


def mano_wrist_pose(hand):
    """World wrist pose (pos, wxyz) of the robot wrist frame that corresponds to the MANO wrist."""
    return hand.mano_trans.copy(), hand.mano_quat[:, 0].copy()


class HandIK:
    def __init__(self, model, side):
        self.m = model
        self.d = mujoco.MjData(model)
        self.side = side
        self.free = model.joint(f"{side}_wrist_joint")
        self.qadr = int(self.free.qposadr[0])
        self.vadr = int(self.free.dofadr[0])
        self.fingers = [n for n in (model.joint(i).name for i in range(model.njnt))
                        if n.startswith(side + "_") and n != f"{side}_wrist_joint"]
        self.f_qadr = np.array([model.joint(n).qposadr[0] for n in self.fingers])
        self.f_vadr = np.array([model.joint(n).dofadr[0] for n in self.fingers])
        self.lo = np.array([model.joint(n).range[0] for n in self.fingers])
        self.hi = np.array([model.joint(n).range[1] for n in self.fingers])
        self.bodies = [model.body(n).id for n in keypoint_body_names(side)]
        self.dofs = np.concatenate([np.arange(self.vadr, self.vadr + 6), self.f_vadr])

    def set(self, pos, wxyz, q):
        self.d.qpos[self.qadr:self.qadr + 3] = pos
        self.d.qpos[self.qadr + 3:self.qadr + 7] = wxyz
        self.d.qpos[self.f_qadr] = q
        mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d)

    def points(self):
        return self.d.xpos[self.bodies].copy()

    def solve(self, target, wrist_pos, wrist_wxyz, q0, pos0, wxyz0, iters=30, w_tip=2.0,
              w_wrist_pos=0.3, w_wrist_rot=0.05, w_prev=0.05, prev=None, extra=()):
        """target: (21, 3). Returns wrist pos, wxyz and finger q."""
        m, d = self.m, self.d
        weights = np.ones(21)
        weights[[4, 8, 12, 16, 20]] = w_tip
        weights[0] = 2.0
        self.set(pos0, wxyz0, q0)
        jacp = np.zeros((3, m.nv))
        R_ref = Rotation.from_quat(wrist_wxyz, scalar_first=True)
        for _ in range(iters):
            P = self.points()
            rows, res = [], []
            for k, b in enumerate(self.bodies):
                mujoco.mj_jacBody(m, d, jacp, None, b)
                rows.append(weights[k] * jacp[:, self.dofs])
                res.append(weights[k] * (target[k] - P[k]))
            # extra point targets: (body id, point in body frame, world target, weight)
            for b, local, tw, w in extra:
                pw = d.xpos[b] + d.xmat[b].reshape(3, 3) @ local
                mujoco.mj_jac(m, d, jacp, None, pw, b)
                rows.append(w * jacp[:, self.dofs]); res.append(w * (tw - pw))
            # wrist regularisation (translation, rotation in world frame)
            pos = d.qpos[self.qadr:self.qadr + 3]
            R = Rotation.from_quat(d.qpos[self.qadr + 3:self.qadr + 7], scalar_first=True)
            J = np.zeros((3, len(self.dofs))); J[:, :3] = np.eye(3)
            rows.append(w_wrist_pos * J); res.append(w_wrist_pos * (wrist_pos - pos))
            # free joint angular dofs are in the body (local) frame: world omega = R @ local
            Jr = np.zeros((3, len(self.dofs))); Jr[:, 3:6] = R.as_matrix()
            err = (R_ref * R.inv()).as_rotvec()
            rows.append(w_wrist_rot * Jr); res.append(w_wrist_rot * err)
            if prev is not None:
                Jq = np.zeros((len(self.fingers), len(self.dofs))); Jq[:, 6:] = np.eye(len(self.fingers))
                rows.append(w_prev * Jq); res.append(w_prev * (prev - d.qpos[self.f_qadr]))
            A = np.vstack(rows); r = np.concatenate(res)
            lam = 1e-3
            dq = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ r)
            full = np.zeros(m.nv); full[self.dofs] = dq
            mujoco.mj_integratePos(m, d.qpos, full, 1.0)
            d.qpos[self.f_qadr] = np.clip(d.qpos[self.f_qadr], self.lo, self.hi)
            q = d.qpos[self.qadr + 3:self.qadr + 7]; d.qpos[self.qadr + 3:self.qadr + 7] = q / np.linalg.norm(q)
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            if np.linalg.norm(dq) < 1e-6:
                break
        return (d.qpos[self.qadr:self.qadr + 3].copy(), d.qpos[self.qadr + 3:self.qadr + 7].copy(),
                d.qpos[self.f_qadr].copy())


def retarget(model, demo, sides, contact_fn=None):
    """Returns {side: dict(pos (T,3), wxyz (T,4), q (T,22), names, err (T,21))}."""
    out = {}
    for side in sides:
        ik = HandIK(model, side)
        hand = demo.hands[side]
        targets = hand.joints_m[:, MANO_KEYPOINT_INDICES]
        mpos, mquat = mano_wrist_pose(hand)
        M = MANO_AXES_IN_WRIST[side]
        T = len(targets)
        P, Q, F, E = np.zeros((T, 3)), np.zeros((T, 4)), np.zeros((T, len(ik.fingers))), np.zeros((T, 21))
        q = np.clip(np.zeros(len(ik.fingers)), ik.lo, ik.hi)
        prev = None
        for t in range(T):
            # robot wrist rotation: R_w = R_mano @ M^T (M columns = MANO axes in wrist frame)
            Rw = Rotation.from_quat(mquat[t], scalar_first=True) * Rotation.from_matrix(M.T)
            wq = Rw.as_quat(scalar_first=True)
            pos0, wxyz0 = (mpos[t], wq) if t == 0 else (P[t - 1], Q[t - 1])
            extra = contact_fn(ik, side, t) if contact_fn else ()
            p, w, q = ik.solve(targets[t], mpos[t], wq, q, pos0, wxyz0, iters=60 if t == 0 else 20, prev=prev,
                               extra=extra)
            prev = q.copy()
            P[t], Q[t], F[t] = p, w, q
            ik.set(p, w, q)
            E[t] = np.linalg.norm(ik.points() - targets[t], axis=1)
        out[side] = {"pos": P, "wxyz": Q, "q": F, "names": ik.fingers, "err": E}
    return out
