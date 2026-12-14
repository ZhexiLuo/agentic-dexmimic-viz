"""Kinematic retargeting of the MANO reference onto the Sharpa Wave hands.

Per frame and per hand, a damped least-squares IK solves the wrist pose (6 DoF free joint) and the 22 finger
joints so that the bench's 21 hand keypoints (wrist frame origin + 20 finger body origins) match the reordered
MANO-21 joints. Fingertips are weighted more strongly because their limit is tighter.
"""

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

# MANO stores wrist, index, middle, pinky, ring, thumb joints, then 5 tips -> bench order wrist, thumb..pinky.
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
KEYPOINT_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
MANO_AXES = {"right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
             "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)}
FINGERTIP_INDICES = (4, 8, 12, 16, 20)
FINGER_NAMES = ["thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP",
                "index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP",
                "middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP",
                "ring_MCP_FE", "ring_MCP_AA", "ring_PIP", "ring_DIP",
                "pinky_CMC", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP"]


def reference_keypoints(demo, side):
    return np.asarray(demo.hands[side].joints_m)[:, MANO_KEYPOINT_INDICES]


def mano_wrist_rotation(demo, side):
    """Wrist measurement frame rotation that the bench associates with the MANO wrist rotation."""
    r = Rotation.from_quat(np.asarray(demo.hands[side].mano_quat)[:, 0], scalar_first=True).as_matrix()
    return r @ MANO_AXES[side].T


class HandKinematics:
    def __init__(self, model, side):
        self.m, self.side = model, side
        self.d = mujoco.MjData(model)
        self.wrist_body = model.body(f"{side}_hand_C_MC").id
        self.bodies = [self.wrist_body] + [model.body(f"{side}_{b}").id
                                           for f in KEYPOINT_BODIES.values() for b in f]
        free = model.joint(f"{side}_wrist_joint")
        self.free_q, self.free_v = int(free.qposadr[0]), int(free.dofadr[0])
        self.fj = [model.joint(f"{side}_{n}") for n in FINGER_NAMES]
        self.fq = np.array([int(j.qposadr[0]) for j in self.fj])
        self.fv = np.array([int(j.dofadr[0]) for j in self.fj])
        self.lo = np.array([j.range[0] for j in self.fj])
        self.hi = np.array([j.range[1] for j in self.fj])
        self.dofs = np.r_[np.arange(self.free_v, self.free_v + 6), self.fv]

    def set(self, pos, quat, fingers):
        q = self.d.qpos
        q[self.free_q:self.free_q + 3] = pos
        q[self.free_q + 3:self.free_q + 7] = quat
        q[self.fq] = fingers
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def points(self):
        return self.d.xpos[self.bodies].copy()

    def solve(self, target, pos, quat, fingers, weights, iters=30, damping=1e-3, rot_prior=None, w_rot=0.0,
              finger_prior=None, w_fp=0.0):
        """Damped least-squares IK over wrist pose + finger joints."""
        pos, quat, fingers = np.array(pos, float), np.array(quat, float), np.array(fingers, float)
        jac = np.zeros((3, self.m.nv))
        sw = np.sqrt(weights)
        for _ in range(iters):
            self.set(pos, quat, fingers)
            p = self.points()
            err = (target - p) * sw[:, None]
            rows, res = [], [err.reshape(-1)]
            for k, b in enumerate(self.bodies):
                mujoco.mj_jacBody(self.m, self.d, jac, None, b)
                rows.append(jac[:, self.dofs] * sw[k])
            J = np.vstack(rows)
            if rot_prior is not None and w_rot > 0:
                cur = Rotation.from_quat(quat, scalar_first=True)
                rerr = (Rotation.from_matrix(rot_prior) * cur.inv()).as_rotvec()
                Jr = np.zeros((3, J.shape[1]))
                # free joint angular dofs are in the body (local) frame
                Jr[:, 3:6] = cur.as_matrix()
                J = np.vstack([J, np.sqrt(w_rot) * Jr])
                res.append(np.sqrt(w_rot) * rerr)
            if finger_prior is not None and w_fp > 0:
                Jf = np.zeros((len(fingers), J.shape[1]))
                Jf[:, 6:] = np.eye(len(fingers))
                J = np.vstack([J, np.sqrt(w_fp) * Jf])
                res.append(np.sqrt(w_fp) * (finger_prior - fingers))
            r = np.concatenate(res)
            dq = np.linalg.solve(J.T @ J + damping * np.eye(J.shape[1]), J.T @ r)
            pos = pos + dq[:3]
            w = dq[3:6]
            quat = (Rotation.from_quat(quat, scalar_first=True) * Rotation.from_rotvec(w)).as_quat(scalar_first=True)
            fingers = np.clip(fingers + dq[6:], self.lo, self.hi)
            if np.linalg.norm(dq) < 1e-6:
                break
        self.set(pos, quat, fingers)
        return pos, quat, fingers, self.points()


def retarget_hand(model, demo, side, smooth=True):
    """Returns wrist pos (T,3), quat wxyz (T,4), finger joints (T,22), robot keypoints (T,21,3)."""
    kin = HandKinematics(model, side)
    target = reference_keypoints(demo, side)
    rot = mano_wrist_rotation(demo, side)
    T = len(target)
    weights = np.ones(21)
    weights[0] = 4.0
    weights[list(FINGERTIP_INDICES)] = 3.0
    fingers = np.clip(np.zeros(22), kin.lo, kin.hi) + 0.1 * (kin.hi - kin.lo)
    P, Q, F, K = np.zeros((T, 3)), np.zeros((T, 4)), np.zeros((T, 22)), np.zeros((T, 21, 3))
    for t in range(T):
        quat0 = Rotation.from_matrix(rot[t]).as_quat(scalar_first=True)
        pos0 = target[t, 0]
        if t > 0:
            quat0, fingers = Q[t - 1], F[t - 1]
            pos0 = P[t - 1] + (target[t, 0] - target[t - 1, 0])
        p, q, f, k = kin.solve(target[t], pos0, quat0, fingers, weights, iters=60 if t == 0 else 25,
                               rot_prior=rot[t], w_rot=0.002, finger_prior=None)
        if t > 0 and np.dot(q, Q[t - 1]) < 0:
            q = -q
        P[t], Q[t], F[t], K[t] = p, q, f, k
    return P, Q, F, K, target
