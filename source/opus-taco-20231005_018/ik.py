"""Keypoint IK: fit each robot hand (free wrist pose + 22 finger joints) to the 21 MANO keypoints.

The cost matches the benchmark's hand-tracking correspondence exactly: the wrist measurement frame origin plus the
origins of the bodies listed in the hand's keypoint map, compared with MANO-21 reordered wrist/thumb..pinky.
Fingertips are weighted more (their limit is tighter), and the wrist orientation is softly tied to the MANO wrist
rotation through the bench's axis correspondence. Kinematics use the task's own MuJoCo model.
"""

import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

# MANO joint order -> wrist, thumb(4), index(4), middle(4), ring(4), pinky(4)
MANO_IDX = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
KEYPOINT_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
# Columns: MANO wrist axes expressed in the robot wrist frame (bench correspondence.yaml)
MANO_AXES = {"right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
             "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)}
TIP_IDX = (4, 8, 12, 16, 20)


class HandModel:
    def __init__(self, model, side):
        self.m, self.side = model, side
        self.d = mujoco.MjData(model)
        self.wrist_jnt = model.joint(f"{side}_wrist_joint").id
        self.wadr = model.jnt_qposadr[self.wrist_jnt]
        self.wrist_body = model.body(f"{side}_hand_C_MC").id
        self.fjoints = [j for j in range(model.njnt) if model.joint(j).name.startswith(side + "_")
                        and j != self.wrist_jnt]
        self.fadr = np.array([model.jnt_qposadr[j] for j in self.fjoints])
        self.fnames = [model.joint(j).name for j in self.fjoints]
        self.lo = model.jnt_range[self.fjoints, 0].copy()
        self.hi = model.jnt_range[self.fjoints, 1].copy()
        self.kp_bodies = [model.body(f"{side}_{b}").id for f in FINGERS for b in KEYPOINT_BODIES[f]]

    def set(self, pos, quat, q):
        self.d.qpos[self.wadr:self.wadr + 3] = pos
        self.d.qpos[self.wadr + 3:self.wadr + 7] = quat
        self.d.qpos[self.fadr] = q
        mujoco.mj_kinematics(self.m, self.d)

    def keypoints(self, pos, quat, q):
        self.set(pos, quat, q)
        return np.vstack([self.d.xpos[self.wrist_body][None], self.d.xpos[self.kp_bodies]])

    def mano_to_wrist_quat(self, mano_root_quat_wxyz):
        Rm = R.from_quat(mano_root_quat_wxyz, scalar_first=True).as_matrix()
        return R.from_matrix(Rm @ MANO_AXES[self.side].T).as_quat(scalar_first=True)


def solve_sequence(model, demo, side, weights=None, rot_weight=0.02, smooth=0.3, log=print):
    """Per-frame IK over the demo for one hand; returns wrist pos (T,3), quat (T,4), finger q (T,22)."""
    hm = HandModel(model, side)
    J = demo.hands[side].joints_m[:, MANO_IDX]          # (T,21,3)
    mq = demo.hands[side].mano_quat[:, 0]
    T = len(J)
    w = np.ones(21) if weights is None else np.asarray(weights)
    if weights is None:
        w[list(TIP_IDX)] = 2.0
        w[0] = 2.0
    P = np.zeros((T, 3)); Q = np.zeros((T, 4)); F = np.zeros((T, len(hm.fadr)))
    q0 = np.clip(np.full(len(hm.fadr), 0.2), hm.lo, hm.hi)
    prev = None
    for t in range(T):
        qm = hm.mano_to_wrist_quat(mq[t])
        Rm = R.from_quat(qm, scalar_first=True)
        if prev is None:
            x0 = np.concatenate([J[t, 0], np.zeros(3), q0])
            base_R = Rm
        else:
            base_R = R.from_quat(prev[1], scalar_first=True)
            x0 = np.concatenate([prev[0], np.zeros(3), prev[2]])
        xprev = x0.copy()

        def resid(x):
            rot = R.from_rotvec(x[3:6]) * base_R
            kp = hm.keypoints(x[:3], rot.as_quat(scalar_first=True), x[6:])
            r = ((kp - J[t]) * w[:, None]).ravel()
            rr = (Rm.inv() * rot).as_rotvec() * rot_weight
            reg = (x - xprev) * smooth * 0.01 if prev is not None else np.zeros(0)
            return np.concatenate([r, rr, reg])

        lo = np.concatenate([np.full(6, -np.inf), hm.lo]); hi = np.concatenate([np.full(6, np.inf), hm.hi])
        x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
        sol = least_squares(resid, x0, bounds=(lo, hi), x_scale="jac", max_nfev=200 if prev is None else 60)
        x = sol.x
        rot = R.from_rotvec(x[3:6]) * base_R
        P[t], Q[t], F[t] = x[:3], rot.as_quat(scalar_first=True), x[6:]
        prev = (P[t], Q[t], F[t])
    kp = np.stack([hm.keypoints(P[t], Q[t], F[t]) for t in range(T)])
    err = np.linalg.norm(kp - J, axis=-1)
    log(f"[ik {side}] keypoint mean max {err.mean(1).max():.4f} tip mean max {err[:, TIP_IDX].mean(1).max():.4f}")
    return P, Q, F, hm.fnames
