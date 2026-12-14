"""Kinematic retargeting: MANO-21 keypoints -> Sharpa Wave wrist pose + 22 finger joints (per frame IK).

The robot keypoints are the benchmark's: the wrist measurement frame (hand_C_MC origin) followed by the
body origins of conf/evaluation/hands/sharpa_wave/keypoints.yaml (thumb..pinky, base->tip).
"""
import numpy as np
import mujoco

# MANO stores wrist, index, middle, pinky, ring, thumb joints, then five tips (h2r order).
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
KEYPOINT_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
TIP_IDS = (4, 8, 12, 16, 20)
# MANO wrist axes expressed in the robot wrist measurement frame (bench correspondence).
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


def human_keypoints(demo, side):
    return np.asarray(demo.hands[side].joints_m)[:, MANO_KEYPOINT_INDICES]


def human_wrist_rotation(demo, side):
    """World rotation of the robot wrist frame implied by the MANO global orientation."""
    q = np.asarray(demo.hands[side].mano_quat)[:, 0]
    return np.stack([quat_to_mat(qi) @ MANO_AXES[side].T for qi in q])


class HandIK:
    def __init__(self, model, side):
        self.m = model
        self.d = mujoco.MjData(model)
        self.side = side
        self.wrist_joint = model.joint(f"{side}_wrist_joint")
        self.wq = int(self.wrist_joint.qposadr[0])
        self.wv = int(self.wrist_joint.dofadr[0])
        self.wrist_body = model.body(f"{side}_hand_C_MC").id
        self.bodies = [self.wrist_body] + [model.body(f"{side}_{b}").id for f in KEYPOINT_BODIES for b in KEYPOINT_BODIES[f]]
        names = [model.joint(j).name for j in range(model.njnt)]
        self.finger_joints = [n for n in names if n.startswith(side + "_") and n != f"{side}_wrist_joint"]
        self.fq = np.array([int(model.joint(n).qposadr[0]) for n in self.finger_joints])
        self.fv = np.array([int(model.joint(n).dofadr[0]) for n in self.finger_joints])
        self.lo = np.array([model.joint(n).range[0] for n in self.finger_joints])
        self.hi = np.array([model.joint(n).range[1] for n in self.finger_joints])
        self.dofs = np.concatenate([np.arange(self.wv, self.wv + 6), self.fv])

    def keypoints(self, qpos):
        self.d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.bodies].copy()

    def solve(self, qpos, target, weights, rot_target=None, rot_weight=0.0, iters=60, damping=1e-3,
              q_prior=None, prior_weight=0.0):
        """Damped Gauss-Newton on wrist (6) + fingers (22). qpos is the full model qpos (modified copy)."""
        q = qpos.copy()
        m, d = self.m, self.d
        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
        sw = np.sqrt(weights)
        for _ in range(iters):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rows, res = [], []
            for k, b in enumerate(self.bodies):
                mujoco.mj_jacBody(m, d, jp, None, b)
                rows.append(sw[k] * jp[:, self.dofs]); res.append(sw[k] * (target[k] - d.xpos[b]))
            if rot_target is not None and rot_weight > 0:
                mujoco.mj_jacBody(m, d, None, jr, self.wrist_body)
                R = d.xmat[self.wrist_body].reshape(3, 3)
                E = rot_target @ R.T
                err = np.zeros(3)
                mujoco.mju_mat2Quat(qe := np.zeros(4), E.reshape(9))
                mujoco.mju_quat2Vel(err, qe, 1.0)
                rows.append(rot_weight * jr[:, self.dofs]); res.append(rot_weight * err)
            if q_prior is not None and prior_weight > 0:
                J = np.zeros((len(self.fq), len(self.dofs))); J[:, 6:] = np.eye(len(self.fq))
                rows.append(prior_weight * J); res.append(prior_weight * (q_prior - q[self.fq]))
            J = np.vstack(rows); r = np.concatenate(res)
            dq = np.linalg.solve(J.T @ J + damping * np.eye(J.shape[1]), J.T @ r)
            v = np.zeros(m.nv); v[self.dofs] = dq
            mujoco.mj_integratePos(m, q, v, 1.0)
            q[self.fq] = np.clip(q[self.fq], self.lo, self.hi)
            if np.linalg.norm(dq) < 1e-6:
                break
        return q


def retarget(model, demo, side, base_qpos, weights=None, rot_weight=0.02):
    """Per-frame IK; returns wrist poses (T,7), finger joints (T,22), and robot keypoints (T,21,3)."""
    ik = HandIK(model, side)
    target = human_keypoints(demo, side)
    rot = human_wrist_rotation(demo, side)
    if weights is None:
        weights = np.ones(21); weights[0] = 4.0; weights[list(TIP_IDS)] = 2.0
    q = base_qpos.copy()
    q[ik.wq:ik.wq + 3] = target[0, 0]
    q[ik.wq + 3:ik.wq + 7] = mat_to_quat(rot[0])
    q[ik.fq] = np.clip(0.2, ik.lo, ik.hi)
    poses, fingers, kps = [], [], []
    for t in range(len(target)):
        q = ik.solve(q, target[t], weights, rot[t], rot_weight, iters=200 if t == 0 else 40)
        poses.append(q[ik.wq:ik.wq + 7].copy()); fingers.append(q[ik.fq].copy()); kps.append(ik.keypoints(q))
    return np.array(poses), np.array(fingers), np.array(kps), ik
