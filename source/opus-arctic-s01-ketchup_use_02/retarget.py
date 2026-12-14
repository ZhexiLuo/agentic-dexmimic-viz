"""Keypoint IK retargeting: fit the free wrist pose and 22 finger joints of each Sharpa Wave hand to the
21 benchmark hand keypoints of the human reference (the same correspondence the benchmark scores).

Damped least squares (Levenberg-Marquardt) on MuJoCo body-origin Jacobians, warm-started frame to frame,
with joint-range clamping. Output: per-frame wrist world pose [x y z qw qx qy qz] and finger joint angles.
"""
import numpy as np
import mujoco

FINGER_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
FINGERTIPS = [4, 8, 12, 16, 20]


def keypoint_bodies(side):
    names = [f"{side}_hand_C_MC"]
    for finger in ("thumb", "index", "middle", "ring", "pinky"):
        names += [f"{side}_{b}" for b in FINGER_BODIES[finger]]
    return names


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def axis_angle_quat(v):
    a = np.linalg.norm(v)
    if a < 1e-12:
        return np.array([1.0, 0, 0, 0])
    return np.r_[np.cos(a / 2), np.sin(a / 2) * v / a]


class HandIK:
    def __init__(self, model, side, finger_joint_names):
        self.m = model
        self.d = mujoco.MjData(model)
        self.side = side
        self.body_ids = [model.body(n).id for n in keypoint_bodies(side)]
        free = model.joint(f"{side}_wrist_joint")
        self.free_q = int(free.qposadr[0])
        self.free_v = int(free.dofadr[0])
        self.fq = np.array([model.joint(n).qposadr[0] for n in finger_joint_names])
        self.fv = np.array([model.joint(n).dofadr[0] for n in finger_joint_names])
        self.lo = model.jnt_range[[model.joint(n).id for n in finger_joint_names], 0]
        self.hi = model.jnt_range[[model.joint(n).id for n in finger_joint_names], 1]
        self.cols = np.r_[np.arange(self.free_v, self.free_v + 6), self.fv]
        w = np.ones(21)
        w[FINGERTIPS] = 3.0
        w[0] = 1.5
        self.w = np.repeat(w, 3)

    def points(self):
        return self.d.xpos[self.body_ids].copy()

    def solve(self, qpos, target, iters=20, lam=1e-3, reg=None):
        """qpos: full model qpos (modified copy returned). target (21,3)."""
        m, d = self.m, self.d
        d.qpos[:] = qpos
        jacp = np.zeros((3, m.nv))
        for _ in range(iters):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            p = self.points()
            err = (target - p).reshape(-1)
            J = np.zeros((63, len(self.cols)))
            for k, b in enumerate(self.body_ids):
                mujoco.mj_jacBody(m, d, jacp, None, b)
                J[3 * k:3 * k + 3] = jacp[:, self.cols]
            Jw = J * self.w[:, None]
            H = Jw.T @ J + lam * np.eye(J.shape[1])
            H[6:, 6:] += 1e-3 * np.eye(len(self.fv))
            g = Jw.T @ err
            dx = np.linalg.solve(H, g)
            # free joint: translation in world frame, rotation in body (local) frame for MuJoCo free joints
            d.qpos[self.free_q:self.free_q + 3] += dx[:3]
            q = d.qpos[self.free_q + 3:self.free_q + 7]
            q = quat_mul(q, axis_angle_quat(dx[3:6]))
            d.qpos[self.free_q + 3:self.free_q + 7] = q / np.linalg.norm(q)
            d.qpos[self.fq] = np.clip(d.qpos[self.fq] + dx[6:], self.lo, self.hi)
            if np.linalg.norm(dx) < 1e-6:
                break
        mujoco.mj_kinematics(m, d)
        return d.qpos.copy(), np.linalg.norm(target - self.points(), axis=1)


def retarget(model, sides, finger_joints, keypoints, init_qpos):
    """keypoints: {side: (T,21,3)}. Returns {side: (wrist (T,7), fingers (T,22))}, errors."""
    out, errs = {}, {}
    for side in sides:
        ik = HandIK(model, side, finger_joints[side])
        kp = keypoints[side]
        T = len(kp)
        q = init_qpos.copy()
        # initialise wrist at reference wrist keypoint
        q[ik.free_q:ik.free_q + 3] = kp[0, 0]
        wrist = np.zeros((T, 7))
        fing = np.zeros((T, len(ik.fq)))
        e = np.zeros((T, 21))
        for t in range(T):
            q, e[t] = ik.solve(q, kp[t], iters=200 if t == 0 else 25)
            wrist[t] = q[ik.free_q:ik.free_q + 7]
            fing[t] = q[ik.fq]
        out[side] = (wrist, fing)
        errs[side] = e
    return out, errs
