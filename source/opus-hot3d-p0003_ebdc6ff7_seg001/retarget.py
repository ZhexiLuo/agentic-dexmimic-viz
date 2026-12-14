"""Keypoint IK retargeting of MANO-21 hand joints onto the Sharpa Wave free-wrist hands.

For every 30 Hz reference frame and each participating hand, solve a damped Gauss-Newton least-squares
problem over the free wrist pose (6 DoF) and 22 finger joints so that the robot keypoints (wrist frame origin
+ 4 bodies per finger, the bench's correspondence order) match the human MANO-21 joints. Solutions are warm
started from the previous frame and regularised towards it for temporal smoothness.
"""

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

# MANO stores wrist, index, middle, pinky, ring, thumb joints, then five tips (thumb..little).
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
FINGER_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
FINGER_ORDER = ("thumb", "index", "middle", "ring", "pinky")
TIP_INDICES = (4, 8, 12, 16, 20)
MANO_AXES = {"right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
             "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)}


class HandModel:
    """Kinematics of one hand inside the task's MuJoCo scene."""

    def __init__(self, model, side, semantics):
        self.m, self.side = model, side
        self.d = mujoco.MjData(model)
        hand = semantics["hands"][side]
        self.wrist_joint = hand["arm"]["joints"][0]
        self.finger_joints = list(hand["fingers"]["joints"])
        self.wrist_body = model.body(hand["wrist_body"]).id
        self.bodies = [self.wrist_body] + [model.body(f"{side}_{b}").id for f in FINGER_ORDER
                                           for b in FINGER_BODIES[f]]
        j = model.joint(self.wrist_joint)
        self.qadr, self.vadr = int(j.qposadr[0]), int(j.dofadr[0])
        self.fq = np.array([model.joint(n).qposadr[0] for n in self.finger_joints])
        self.fv = np.array([model.joint(n).dofadr[0] for n in self.finger_joints])
        self.lo = np.array([model.joint(n).range[0] for n in self.finger_joints])
        self.hi = np.array([model.joint(n).range[1] for n in self.finger_joints])
        self.cols = np.concatenate([np.arange(self.vadr, self.vadr + 6), self.fv])

    def set(self, pos, quat, fingers):
        self.d.qpos[self.qadr:self.qadr + 3] = pos
        self.d.qpos[self.qadr + 3:self.qadr + 7] = quat
        self.d.qpos[self.fq] = fingers
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def keypoints(self):
        return self.d.xpos[self.bodies].copy()

    def jacobian(self):
        J = np.zeros((len(self.bodies) * 3, len(self.cols)))
        jp = np.zeros((3, self.m.nv))
        for k, b in enumerate(self.bodies):
            mujoco.mj_jacBody(self.m, self.d, jp, None, b)
            J[3 * k:3 * k + 3] = jp[:, self.cols]
        return J


def solve_frame(hm, target, pos, quat, fingers, weights, iters=30, reg=None, damping=1e-4):
    """Damped Gauss-Newton on the weighted keypoint residual; free-joint velocity is (world lin, local ang)."""
    pos, quat, fingers = pos.copy(), quat.copy(), fingers.copy()
    w = np.repeat(weights, 3)
    for _ in range(iters):
        hm.set(pos, quat, fingers)
        r = (target - hm.keypoints()).reshape(-1)
        J = hm.jacobian()
        A = J.T @ (w[:, None] * J) + damping * np.eye(J.shape[1])
        b = J.T @ (w * r)
        if reg is not None:
            ref_f, lam = reg
            A[6:, 6:] += lam * np.eye(len(fingers))
            b[6:] += lam * (ref_f - fingers)
        dx = np.linalg.solve(A, b)
        step = np.linalg.norm(dx)
        if step > 0.3:
            dx *= 0.3 / step
        pos = pos + dx[:3]
        quat = (R.from_quat(quat, scalar_first=True) * R.from_rotvec(dx[3:6])).as_quat(scalar_first=True)
        fingers = np.clip(fingers + dx[6:], hm.lo, hm.hi)
        if step < 1e-6:
            break
    hm.set(pos, quat, fingers)
    return pos, quat, fingers, hm.keypoints()


def retarget_hand(model, semantics, side, joints_m, mano_quat0, tip_weight=3.0, smooth=0.05):
    """IK over all frames of one hand. Returns wrist pos (T,3), quat wxyz (T,4), fingers (T,22), keypoints."""
    hm = HandModel(model, side, semantics)
    targets = joints_m[:, MANO_KEYPOINT_INDICES]
    weights = np.ones(21)
    weights[list(TIP_INDICES)] = tip_weight
    weights[0] = 2.0
    T = len(targets)
    P, Q, F, K = np.zeros((T, 3)), np.zeros((T, 4)), np.zeros((T, len(hm.finger_joints))), np.zeros((T, 21, 3))
    fingers = np.clip(np.full(len(hm.finger_joints), 0.2), hm.lo, hm.hi)
    for i in range(T):
        rot0 = R.from_quat(mano_quat0[i], scalar_first=True).as_matrix() @ MANO_AXES[side].T
        if i == 0:
            pos, quat = targets[i, 0].copy(), R.from_matrix(rot0).as_quat(scalar_first=True)
            iters, reg = 200, None
        else:
            pos, quat = targets[i, 0] + (P[i - 1] - targets[i - 1, 0]), Q[i - 1]
            iters, reg = 30, (F[i - 1], smooth)
        P[i], Q[i], F[i], K[i] = solve_frame(hm, targets[i], pos, quat, fingers, weights, iters=iters, reg=reg)
        fingers = F[i]
        if Q[i][0] < 0:
            Q[i] = -Q[i]
    return P, Q, F, K, targets
