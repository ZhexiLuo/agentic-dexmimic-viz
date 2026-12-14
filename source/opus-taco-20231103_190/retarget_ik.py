"""Kinematic retargeting: per-frame damped least-squares IK of the Sharpa Wave hands to MANO-21 keypoints.

The robot keypoints are the benchmark's correspondence (wrist frame origin + 20 finger body origins); the human
keypoints are the demo's MANO joints in wrist, thumb..pinky order. Each frame warm-starts from the previous one.
Optionally, a contact term pulls selected fingertip pads onto the object surface (grasp shaping).
"""

import numpy as np
import mujoco

# MANO stores wrist, then index, middle, pinky, ring, thumb joints, followed by five fingertips.
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
KEYPOINT_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
# Fingertip pad points of the bench correspondence (body frame).
PAD_POINTS = {"thumb": [0.001396, 0.0, 0.000319], "index": [0.003567, 0.0, -0.001245],
              "middle": [0.003567, 0.0, -0.001245], "ring": [0.003567, 0.0, -0.001245],
              "pinky": [0.003567, 0.0, -0.001245]}
# Columns of the matrix: MANO wrist axes expressed in the robot wrist measurement frame.
MANO_AXES = {"right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
             "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)}


def quat_to_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def mat_to_quat(r):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(r, float).reshape(9))
    return q / np.linalg.norm(q)


class HandModel:
    """Kinematic view of one hand in the task's MuJoCo scene."""

    def __init__(self, model, side):
        self.m, self.side = model, side
        self.free = model.joint(f"{side}_wrist_joint")
        self.qadr, self.dadr = int(self.free.qposadr[0]), int(self.free.dofadr[0])
        self.carriage = model.body(f"{side}_wrist_carriage").id
        self.wrist = model.body(f"{side}_hand_C_MC").id
        self.finger_joints = [j for j in range(model.njnt)
                              if model.jnt_bodyid[j] != self.carriage and model.joint(j).name.startswith(side + "_")
                              and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        self.finger_names = [model.joint(j).name for j in self.finger_joints]
        self.fq = np.array([model.jnt_qposadr[j] for j in self.finger_joints])
        self.fd = np.array([model.jnt_dofadr[j] for j in self.finger_joints])
        self.lo = model.jnt_range[self.finger_joints, 0].copy()
        self.hi = model.jnt_range[self.finger_joints, 1].copy()
        self.dofs = np.r_[np.arange(self.dadr, self.dadr + 6), self.fd]
        self.kp_bodies = [self.wrist] + [model.body(f"{side}_{b}").id for f in FINGERS for b in KEYPOINT_BODIES[f]]
        self.tip_bodies = [model.body(f"{side}_{f}_fingertip").id for f in FINGERS]
        self.pads = np.array([PAD_POINTS[f] for f in FINGERS])

    def set(self, data, x):
        """x = [pos(3), quat(4), fingers(22)]."""
        data.qpos[self.qadr:self.qadr + 7] = x[:7]
        data.qpos[self.fq] = x[7:]

    def get(self, data):
        return np.r_[data.qpos[self.qadr:self.qadr + 7], data.qpos[self.fq]]

    def keypoints(self, data):
        return data.xpos[self.kp_bodies].copy()

    def pad_points(self, data):
        return np.array([data.xpos[b] + data.xmat[b].reshape(3, 3) @ p for b, p in zip(self.tip_bodies, self.pads)])


def mano_targets(demo, side):
    return np.asarray(demo.hands[side].joints_m)[:, MANO_KEYPOINT_INDICES]


def mano_wrist_rotation(demo, side):
    """Robot wrist frame rotation implied by the MANO global orientation (bench correspondence)."""
    q = np.asarray(demo.hands[side].mano_quat)[:, 0]
    return np.array([quat_to_mat(qi) @ MANO_AXES[side].T for qi in q])


def solve_frame(hm, data, x0, target, weights, rot_prior=None, rot_w=0.0, iters=30, damping=1e-4,
                contact=None, reg_x=None, reg_w=0.0):
    """Damped least-squares on keypoints. contact: list of (finger_idx, point_world, normal, weight)."""
    m = hm.m
    x = x0.copy()
    jacp = np.zeros((3, m.nv))
    jacr = np.zeros((3, m.nv))
    nd = len(hm.dofs)
    for _ in range(iters):
        hm.set(data, x)
        mujoco.mj_kinematics(m, data)
        mujoco.mj_comPos(m, data)
        rows, res = [], []
        for k, b in enumerate(hm.kp_bodies):
            if weights[k] <= 0:
                continue
            mujoco.mj_jacBody(m, data, jacp, jacr, b)
            rows.append(weights[k] * jacp[:, hm.dofs])
            res.append(weights[k] * (target[k] - data.xpos[b]))
        if rot_prior is not None and rot_w > 0:
            mujoco.mj_jacBody(m, data, jacp, jacr, hm.wrist)
            R = data.xmat[hm.wrist].reshape(3, 3)
            E = rot_prior @ R.T
            q = mat_to_quat(E)
            v = np.zeros(3)
            mujoco.mju_quat2Vel(v, q, 1.0)
            rows.append(rot_w * jacr[:, hm.dofs])
            res.append(rot_w * v)
        if contact:
            for fi, p_w, n_w, w in contact:
                b = hm.tip_bodies[fi]
                pad = data.xpos[b] + data.xmat[b].reshape(3, 3) @ hm.pads[fi]
                mujoco.mj_jac(m, data, jacp, jacr, pad, b)
                rows.append(w * jacp[:, hm.dofs])
                res.append(w * (p_w - pad))
        if reg_x is not None and reg_w > 0:
            J = np.zeros((len(hm.fd), nd))
            J[:, 6:] = np.eye(len(hm.fd))
            rows.append(reg_w * J)
            res.append(reg_w * (reg_x[7:] - x[7:]))
        J = np.vstack(rows)
        r = np.concatenate(res)
        dq = np.linalg.solve(J.T @ J + damping * np.eye(nd), J.T @ r)
        # integrate free joint
        qpos = np.zeros(m.nq)
        qpos[hm.qadr:hm.qadr + 7] = x[:7]
        dqf = np.zeros(m.nv)
        dqf[hm.dadr:hm.dadr + 6] = dq[:6]
        mujoco.mj_integratePos(m, qpos, dqf, 1.0)
        x[:7] = qpos[hm.qadr:hm.qadr + 7]
        x[7:] = np.clip(x[7:] + dq[6:], hm.lo, hm.hi)
        if np.linalg.norm(dq) < 1e-6:
            break
    hm.set(data, x)
    mujoco.mj_kinematics(m, data)
    return x


def wrist_to_carriage(hm, data, x):
    """Carriage pose equals the free-joint qpos; the wrist body sits at a fixed offset (identity here)."""
    return x[:7]
