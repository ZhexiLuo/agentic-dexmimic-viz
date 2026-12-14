"""Keypoint inverse kinematics: fit the robot wrist pose and finger joints to the MANO-21 human keypoints.

The robot keypoints are exactly the bench's hand-tracking points (wrist measurement frame + 20 body origins),
so minimizing this residual minimizes the scored hand keypoint / fingertip errors.
"""
import numpy as np
import mujoco

# MANO order (wrist, index, middle, pinky, ring, thumb, 5 tips) -> wrist, thumb..pinky with 4 points each.
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
FINGER_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
FINGERTIP_INDICES = (4, 8, 12, 16, 20)
# MANO wrist axes expressed in the robot wrist frame (bench correspondence, used only as an initial guess).
MANO_AXES = {"right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
             "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)}


def quat_to_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def mat_to_quat(m):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(m, float).reshape(9))
    return q


class HandIK:
    def __init__(self, model, side, finger_joint_names):
        self.m, self.side = model, side
        self.d = mujoco.MjData(model)
        self.wrist_joint = model.joint(f"{side}_wrist_joint")
        self.wrist_body = model.body(f"{side}_hand_C_MC").id
        self.bodies = [model.body(f"{side}_{b}").id for f in FINGER_BODIES.values() for b in f]
        self.fj = [model.joint(n) for n in finger_joint_names]
        self.qadr = np.array([j.qposadr[0] for j in self.fj])
        self.dadr = np.array([j.dofadr[0] for j in self.fj])
        self.lo = np.array([j.range[0] for j in self.fj])
        self.hi = np.array([j.range[1] for j in self.fj])
        w0 = self.wrist_joint.dofadr[0]
        self.dofs = np.concatenate([np.arange(w0, w0 + 6), self.dadr])
        self.wq = self.wrist_joint.qposadr[0]

    def points(self):
        return np.vstack([self.d.xpos[self.wrist_body][None], self.d.xpos[self.bodies]])

    def set(self, wrist_pos, wrist_quat, q):
        self.d.qpos[self.wq:self.wq + 3] = wrist_pos
        self.d.qpos[self.wq + 3:self.wq + 7] = wrist_quat
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def solve(self, target, wrist_pos, wrist_quat, q, iters=60, weights=None, reg=1e-3, q_prior=None, prior_w=0.0):
        """Damped Gauss-Newton on 21 keypoints. Returns (wrist_pos, wrist_quat, q, per-point errors)."""
        m, d = self.m, self.d
        if weights is None:
            weights = np.ones(21)
            weights[list(FINGERTIP_INDICES)] = 2.0
        sw = np.repeat(np.sqrt(weights), 3)
        self.set(wrist_pos, wrist_quat, q)
        jacp = np.zeros((3, m.nv))
        ids = [self.wrist_body] + self.bodies
        n = len(self.dofs)
        for it in range(iters):
            pts = self.points()
            r = (target - pts).reshape(-1)
            J = np.zeros((63, n))
            for k, b in enumerate(ids):
                mujoco.mj_jacBody(m, d, jacp, None, b)
                J[3 * k:3 * k + 3] = jacp[:, self.dofs]
            Jw, rw = J * sw[:, None], r * sw
            H = Jw.T @ Jw + reg * np.eye(n)
            g = Jw.T @ rw
            if q_prior is not None and prior_w > 0:
                qc = d.qpos[self.qadr]
                H[6:, 6:] += prior_w * np.eye(n - 6)
                g[6:] += prior_w * (q_prior - qc)
            dx = np.linalg.solve(H, g)
            dq = np.zeros(m.nv)
            dq[self.dofs] = dx
            mujoco.mj_integratePos(m, d.qpos, dq, 1.0)
            d.qpos[self.qadr] = np.clip(d.qpos[self.qadr], self.lo, self.hi)
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            if np.abs(dx).max() < 1e-6:
                break
        err = np.linalg.norm(target - self.points(), axis=1)
        return (d.qpos[self.wq:self.wq + 3].copy(), d.qpos[self.wq + 3:self.wq + 7].copy(),
                d.qpos[self.qadr].copy(), err)


def human_keypoints(demo, side):
    return np.asarray(demo.hands[side].joints_m)[:, MANO_KEYPOINT_INDICES]


def initial_wrist(demo, side):
    """Wrist pose from MANO: position = MANO wrist joint, rotation = R_mano @ axes^T."""
    h = demo.hands[side]
    pos = np.asarray(h.joints_m)[:, 0]
    quats = []
    for qm in np.asarray(h.mano_quat)[:, 0]:
        R = quat_to_mat(qm) @ MANO_AXES[side].T
        quats.append(mat_to_quat(R))
    return pos, np.array(quats)


def retarget(model, demo, side, finger_joint_names, iters=80):
    """Per-frame keypoint IK with warm start. Returns dict with wrist_pos (T,3), wrist_quat (T,4), q (T,22), err (T,21)."""
    ik = HandIK(model, side, finger_joint_names)
    target = human_keypoints(demo, side)
    wp, wq = initial_wrist(demo, side)
    T = len(target)
    out = {"wrist_pos": np.zeros((T, 3)), "wrist_quat": np.zeros((T, 4)), "q": np.zeros((T, len(ik.qadr))),
           "err": np.zeros((T, 21))}
    q = np.clip(np.zeros(len(ik.qadr)), ik.lo, ik.hi)
    pos, quat = wp[0], wq[0]
    for i in range(T):
        if i == 0:
            pos, quat = wp[0], wq[0]
        p, qq, q, e = ik.solve(target[i], pos, quat, q, iters=iters if i else 300)
        out["wrist_pos"][i], out["wrist_quat"][i], out["q"][i], out["err"][i] = p, qq, q, e
        pos, quat = p, qq
    return out


def finger_ik(ik, wrist_pos, wrist_quat, q0, targets, weights, iters=40, reg=1e-4):
    """Finger-only IK (wrist fixed) toward keypoint targets [21,3] with per-point weights [21]."""
    m, d = ik.m, ik.d
    ik.set(wrist_pos, wrist_quat, q0)
    jacp = np.zeros((3, m.nv))
    ids = [ik.wrist_body] + ik.bodies
    sw = np.repeat(np.sqrt(weights), 3)
    n = len(ik.dadr)
    for _ in range(iters):
        r = (targets - ik.points()).reshape(-1) * sw
        J = np.zeros((63, n))
        for k, b in enumerate(ids):
            if weights[k] == 0:
                continue
            mujoco.mj_jacBody(m, d, jacp, None, b)
            J[3 * k:3 * k + 3] = jacp[:, ik.dadr]
        J *= sw[:, None]
        dx = np.linalg.solve(J.T @ J + reg * np.eye(n), J.T @ r)
        q = np.clip(d.qpos[ik.qadr] + dx, ik.lo, ik.hi)
        d.qpos[ik.qadr] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        if np.abs(dx).max() < 1e-6:
            break
    return d.qpos[ik.qadr].copy()
