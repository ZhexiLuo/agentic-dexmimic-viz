"""Keypoint IK retargeting of the MANO reference onto the Sharpa Wave hand (non-neural).

For every 30 Hz reference frame we solve a damped Gauss-Newton IK over the free wrist pose (6 DoF) and the
22 finger joints of each participating hand, matching the benchmark's 21 hand keypoints (wrist measurement
frame + body origins listed in the bench correspondence) to the MANO keypoints in the same order, with a soft
wrist-orientation prior from the MANO wrist rotation and the bench's axis correspondence. Frames are solved
sequentially with warm start, then smoothed in time.
"""

import numpy as np
import mujoco

# MANO (16 joints + 5 tips) -> benchmark keypoint order (wrist, thumb x4, index x4, middle x4, ring x4, pinky x4)
MANO_INDICES = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
FINGER_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
# Columns: MANO x, y, z axes expressed in the wrist measurement frame (bench correspondence.yaml)
MANO_AXES_IN_WRIST = {
    "right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
    "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float),
}


def quat_to_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def mat_to_quat(m):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(m, float).reshape(9))
    return q / np.linalg.norm(q)


def rot_log(m):
    """Axis-angle vector of a rotation matrix."""
    q = mat_to_quat(m)
    if q[0] < 0:
        q = -q
    v = q[1:]
    s = np.linalg.norm(v)
    if s < 1e-12:
        return 2 * v
    return 2 * np.arctan2(s, q[0]) * v / s


def keypoint_bodies(side):
    names = [f"{side}_hand_C_MC"]
    for finger in ("thumb", "index", "middle", "ring", "pinky"):
        names += [f"{side}_{b}" for b in FINGER_BODIES[finger]]
    return names


class HandIK:
    def __init__(self, model, side):
        self.m = model
        self.d = mujoco.MjData(model)
        self.side = side
        self.wrist_joint = model.joint(f"{side}_wrist_joint")
        self.qadr = self.wrist_joint.qposadr[0]
        self.vadr = self.wrist_joint.dofadr[0]
        self.finger_joints = [model.joint(j) for j in range(model.njnt)
                              if model.joint(j).name.startswith(f"{side}_") and model.jnt_type[j] in (2, 3)]
        self.fq = np.array([j.qposadr[0] for j in self.finger_joints])
        self.fv = np.array([j.dofadr[0] for j in self.finger_joints])
        self.lo = np.array([model.jnt_range[j.id][0] for j in self.finger_joints])
        self.hi = np.array([model.jnt_range[j.id][1] for j in self.finger_joints])
        self.dofs = np.concatenate([np.arange(self.vadr, self.vadr + 6), self.fv])
        self.bodies = [model.body(n).id for n in keypoint_bodies(side)]
        self.wrist_body = model.body(f"{side}_hand_C_MC").id
        self.axes = MANO_AXES_IN_WRIST[side]

    def keypoints(self, qpos):
        self.d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.bodies].copy()

    def solve(self, qpos, target_kp, target_wrist_R, iters=30, w_rot=0.03, damping=1e-4,
              kp_weights=None, q_prev=None, w_smooth=0.0, freeze_wrist=False):
        m, d = self.m, self.d
        qpos = qpos.copy()
        nb = len(self.bodies)
        w = np.ones(nb) if kp_weights is None else kp_weights
        jacp = np.zeros((3, m.nv))
        for _ in range(iters):
            d.qpos[:] = qpos
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rows, res = [], []
            for k, b in enumerate(self.bodies):
                mujoco.mj_jacBody(m, d, jacp, None, b)
                rows.append(w[k] * jacp[:, self.dofs])
                res.append(w[k] * (target_kp[k] - d.xpos[b]))
            # wrist orientation prior (world-frame rotation error)
            jacr = np.zeros((3, m.nv))
            mujoco.mj_jacBody(m, d, None, jacr, self.wrist_body)
            Rw = d.xmat[self.wrist_body].reshape(3, 3)
            err = rot_log(target_wrist_R @ Rw.T)
            rows.append(w_rot * jacr[:, self.dofs])
            res.append(w_rot * err)
            J = np.vstack(rows)
            r = np.concatenate(res)
            if freeze_wrist:
                J = J.copy()
                J[:, :6] = 0.0
            H = J.T @ J + damping * np.eye(J.shape[1])
            g = J.T @ r
            if q_prev is not None and w_smooth > 0:
                dqf = qpos[self.fq] - q_prev[self.fq]
                H[6:, 6:] += w_smooth * np.eye(len(self.fq))
                g[6:] -= w_smooth * dqf
            dx = np.linalg.solve(H, g)
            dv = np.zeros(m.nv)
            dv[self.dofs] = dx
            mujoco.mj_integratePos(m, qpos, dv, 1.0)
            qpos[self.fq] = np.clip(qpos[self.fq], self.lo, self.hi)
            if np.linalg.norm(dx) < 1e-6:
                break
        return qpos


def wrist_target_rotation(mano_quat_wxyz, side):
    R_mano = quat_to_mat(mano_quat_wxyz)
    return R_mano @ MANO_AXES_IN_WRIST[side].T


def retarget(model, demo, sides, park_qpos, iters_first=200, iters=30, smooth_sigma=1.0):
    """Returns per-frame qpos (T, nq) with the participating hands retargeted."""
    T = len(demo.time_s)
    plan = np.zeros((T, model.nq))
    qpos = park_qpos.copy()
    solvers = {s: HandIK(model, s) for s in sides}
    for s in sides:
        h = demo.hands[s]
        Rw = wrist_target_rotation(h.mano_quat[0, 0], s)
        qpos[solvers[s].qadr:solvers[s].qadr + 3] = h.joints_m[0, 0]
        qpos[solvers[s].qadr + 3:solvers[s].qadr + 7] = mat_to_quat(Rw)
    for t in range(T):
        prev = qpos.copy()
        for s in sides:
            h = demo.hands[s]
            kp = h.joints_m[t, MANO_INDICES]
            Rw = wrist_target_rotation(h.mano_quat[t, 0], s)
            qpos = solvers[s].solve(qpos, kp, Rw, iters=iters_first if t == 0 else iters,
                                    q_prev=None if t == 0 else prev, w_smooth=1e-3)
        plan[t] = qpos
    if smooth_sigma and smooth_sigma > 0:
        plan = smooth_plan(model, plan, sides, solvers, smooth_sigma)
    return plan, solvers


def smooth_plan(model, plan, sides, solvers, sigma):
    from scipy.ndimage import gaussian_filter1d
    out = plan.copy()
    for s in sides:
        sv = solvers[s]
        a = sv.qadr
        out[:, a:a + 3] = gaussian_filter1d(plan[:, a:a + 3], sigma, axis=0, mode="nearest")
        q = plan[:, a + 3:a + 7].copy()
        for t in range(1, len(q)):
            if np.dot(q[t], q[t - 1]) < 0:
                q[t] = -q[t]
        q = gaussian_filter1d(q, sigma, axis=0, mode="nearest")
        out[:, a + 3:a + 7] = q / np.linalg.norm(q, axis=1, keepdims=True)
        out[:, sv.fq] = gaussian_filter1d(plan[:, sv.fq], sigma, axis=0, mode="nearest")
    return out
