"""Keypoint IK: fit each robot hand (free wrist + 22 finger joints) to the MANO-21 human keypoints.

The robot keypoints are the bench's: the wrist body origin followed by four body origins per finger
(thumb, index, middle, ring, pinky). The human keypoints are MANO-21 reordered the same way.
Solved per frame with damped least squares on the MuJoCo task model, warm-started from the previous frame.
"""
import numpy as np
import mujoco

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
KEYPOINT_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
# MANO stores wrist, index, middle, pinky, ring, thumb joints, then five tips (bench order).
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
TIP_INDICES = (4, 8, 12, 16, 20)
MANO_AXES = {"right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
             "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)}


def quat_to_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def mat_to_quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q / np.linalg.norm(q)


class HandIK:
    def __init__(self, model, semantics, side):
        self.m = model
        self.d = mujoco.MjData(model)
        self.side = side
        hand = semantics["hands"][side]
        self.wrist_body = model.body(hand["wrist_body"]).id
        self.wrist_joint = model.joint(hand["arm"]["joints"][0])
        self.finger_joints = [model.joint(n) for n in hand["fingers"]["joints"]]
        self.qadr_wrist = int(self.wrist_joint.qposadr[0])
        self.dadr_wrist = int(self.wrist_joint.dofadr[0])
        self.qadr_f = np.array([int(j.qposadr[0]) for j in self.finger_joints])
        self.dadr_f = np.array([int(j.dofadr[0]) for j in self.finger_joints])
        self.dofs = np.concatenate([np.arange(self.dadr_wrist, self.dadr_wrist + 6), self.dadr_f])
        self.lo = np.array([model.jnt_range[j.id][0] for j in self.finger_joints])
        self.hi = np.array([model.jnt_range[j.id][1] for j in self.finger_joints])
        self.bodies = [self.wrist_body] + [model.body(f"{side}_{b}").id for f in FINGERS for b in KEYPOINT_BODIES[f]]
        self.jacp = np.zeros((3, model.nv))

    def keypoints(self, q_wrist, q_fingers):
        self.d.qpos[self.qadr_wrist:self.qadr_wrist + 7] = q_wrist
        self.d.qpos[self.qadr_f] = q_fingers
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.bodies].copy()

    def solve(self, target, q_wrist, q_fingers, iters=60, weights=None, damping=1e-4, finger_reg=1e-3,
              q_prev=None, smooth=0.0):
        """target (21,3). Returns (q_wrist(7), q_fingers(22), keypoints)."""
        m, d = self.m, self.d
        w = np.ones(21) if weights is None else np.asarray(weights, float)
        qw = np.array(q_wrist, float)
        qf = np.array(q_fingers, float)
        nd = len(self.dofs)
        for _ in range(iters):
            d.qpos[self.qadr_wrist:self.qadr_wrist + 7] = qw
            d.qpos[self.qadr_f] = qf
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            J = np.zeros((63, nd))
            err = np.zeros(63)
            for k, b in enumerate(self.bodies):
                mujoco.mj_jacBody(m, d, self.jacp, None, b)
                J[3 * k:3 * k + 3] = self.jacp[:, self.dofs] * w[k]
                err[3 * k:3 * k + 3] = (target[k] - d.xpos[b]) * w[k]
            H = J.T @ J + damping * np.eye(nd)
            H[6:, 6:] += finger_reg * np.eye(nd - 6)
            g = J.T @ err
            if q_prev is not None and smooth > 0:
                H[6:, 6:] += smooth * np.eye(nd - 6)
                g[6:] += smooth * (q_prev - qf)
            dq = np.linalg.solve(H, g)
            dq = np.clip(dq, -0.2, 0.2)
            # integrate wrist (free joint: lin world, ang body-local)
            qtmp = d.qpos.copy()
            v = np.zeros(m.nv)
            v[self.dofs] = dq
            mujoco.mj_integratePos(m, qtmp, v, 1.0)
            qw = qtmp[self.qadr_wrist:self.qadr_wrist + 7].copy()
            qw[3:] /= np.linalg.norm(qw[3:])
            qf = np.clip(qtmp[self.qadr_f], self.lo, self.hi)
            if np.abs(dq).max() < 1e-5:
                break
        kp = self.keypoints(qw, qf)
        return qw, qf, kp


def human_keypoints(demo, side):
    return np.asarray(demo.hands[side].joints_m)[:, MANO_KEYPOINT_INDICES]


def initial_wrist(demo, side, t):
    """Wrist pose from the MANO wrist joint and the bench's axis correspondence."""
    j = np.asarray(demo.hands[side].joints_m)[t]
    Rm = quat_to_mat(np.asarray(demo.hands[side].mano_quat)[t, 0])
    Rw = Rm @ MANO_AXES[side].T
    return np.concatenate([j[0], mat_to_quat(Rw)])


def retarget(model, semantics, demo, side, iters=80):
    """Retarget every frame of one hand. Returns wrist (T,7), fingers (T,22), errors (T,21)."""
    ik = HandIK(model, semantics, side)
    H = human_keypoints(demo, side)
    T = len(H)
    qf = np.clip(np.full(22, 0.2), ik.lo, ik.hi)
    qw = initial_wrist(demo, side, 0)
    W, F, E = np.zeros((T, 7)), np.zeros((T, 22)), np.zeros((T, 21))
    for t in range(T):
        if t == 0:
            qw, qf, kp = ik.solve(H[t], qw, qf, iters=300)
        else:
            qw, qf, kp = ik.solve(H[t], qw, qf, iters=iters, q_prev=F[t - 1], smooth=1e-3)
        W[t], F[t] = qw, qf
        E[t] = np.linalg.norm(kp - H[t], axis=1)
    return W, F, E
