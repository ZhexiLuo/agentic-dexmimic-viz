"""Kinematics helpers for the vw_free_sharpa_wave task: model, keypoints, IK."""
import json
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as Rot

# MANO-21 order used by the bench for the hand tracking reference (wrist, then thumb..pinky, tip last).
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
# Correspondence wrist axes (conf/evaluation/hands/sharpa_wave/correspondence.yaml).
MANO_AXES = {'right': np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
             'left': np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)}
# Hand keypoint bodies per hand, in the bench order (thumb..pinky, base to tip).
KEYPOINT_BODIES = {
    'thumb': ['{s}_thumb_MC', '{s}_thumb_PP', '{s}_thumb_DP', '{s}_thumb_fingertip'],
    'index': ['{s}_index_PP', '{s}_index_MP', '{s}_index_DP', '{s}_index_fingertip'],
    'middle': ['{s}_middle_PP', '{s}_middle_MP', '{s}_middle_DP', '{s}_middle_fingertip'],
    'ring': ['{s}_ring_PP', '{s}_ring_MP', '{s}_ring_DP', '{s}_ring_fingertip'],
    'pinky': ['{s}_pinky_PP', '{s}_pinky_MP', '{s}_pinky_DP', '{s}_pinky_fingertip'],
}
FINGERTIP_LOCAL = {'thumb': [0.001396, 0.0, 0.000319], 'index': [0.003567, 0.0, -0.001245],
                   'middle': [0.003567, 0.0, -0.001245], 'ring': [0.003567, 0.0, -0.001245],
                   'pinky': [0.003567, 0.0, -0.001245]}
# MANO pad vertices matching those robot pad points (thumb..pinky).
PAD_VERTICES = (766, 327, 442, 578, 694)


class HandModel:
    """One hand of the task model: joint addresses, keypoint bodies, fingertip pad points."""

    def __init__(self, model, side):
        self.model = model
        self.side = side
        self.wrist_body = model.body(f'{side}_hand_C_MC').id
        self.keypoint_bodies = [model.body(n.format(s=side)).id
                                for finger in ('thumb', 'index', 'middle', 'ring', 'pinky')
                                for n in KEYPOINT_BODIES[finger]]
        self.tip_bodies = [model.body(KEYPOINT_BODIES[f][-1].format(s=side)).id
                           for f in ('thumb', 'index', 'middle', 'ring', 'pinky')]
        self.tip_local = np.array([FINGERTIP_LOCAL[f] for f in ('thumb', 'index', 'middle', 'ring', 'pinky')])
        self.finger_joints = [model.joint(f'{side}_{n}').id for n in (
            'thumb_CMC_FE', 'thumb_CMC_AA', 'thumb_MCP_FE', 'thumb_MCP_AA', 'thumb_IP',
            'index_MCP_FE', 'index_MCP_AA', 'index_PIP', 'index_DIP',
            'middle_MCP_FE', 'middle_MCP_AA', 'middle_PIP', 'middle_DIP',
            'ring_MCP_FE', 'ring_MCP_AA', 'ring_PIP', 'ring_DIP',
            'pinky_CMC', 'pinky_MCP_FE', 'pinky_MCP_AA', 'pinky_PIP', 'pinky_DIP')]
        self.finger_names = [n for n in (
            'thumb_CMC_FE', 'thumb_CMC_AA', 'thumb_MCP_FE', 'thumb_MCP_AA', 'thumb_IP',
            'index_MCP_FE', 'index_MCP_AA', 'index_PIP', 'index_DIP',
            'middle_MCP_FE', 'middle_MCP_AA', 'middle_PIP', 'middle_DIP',
            'ring_MCP_FE', 'ring_MCP_AA', 'ring_PIP', 'ring_DIP',
            'pinky_CMC', 'pinky_MCP_FE', 'pinky_MCP_AA', 'pinky_PIP', 'pinky_DIP')]
        self.qpos_adr = np.array([model.jnt_qposadr[j] for j in self.finger_joints])
        self.dof_adr = np.array([model.jnt_dofadr[j] for j in self.finger_joints])
        self.lo = np.array([model.jnt_range[j][0] for j in self.finger_joints])
        self.hi = np.array([model.jnt_range[j][1] for j in self.finger_joints])
        self.wrist_joint = model.joint(f'{side}_wrist_joint').id
        self.wrist_qadr = model.jnt_qposadr[self.wrist_joint]
        # Flexion joints: positive values curl the finger toward the palm (+x local).
        self.flex_mask = np.array([('AA' not in n) for n in self.finger_names], float)


def build_model(task):
    return mujoco.MjModel.from_xml_path(str(task.scene_xml))


def set_wrist(model, data, side, pose7):
    j = model.joint(f'{side}_wrist_joint').id
    a = model.jnt_qposadr[j]
    data.qpos[a:a + 7] = pose7


def hand_keypoints(model, data, hand):
    """World positions (21, 3) of the hand keypoints: wrist frame origin, then 20 finger bodies."""
    w = hand.wrist_body
    return np.concatenate((data.xpos[w][None], data.xpos[hand.keypoint_bodies]), axis=0)


def hand_tips(model, data, hand):
    """World positions (5, 3) of the fingertip pad correspondence points (thumb..pinky)."""
    out = []
    for b, local in zip(hand.tip_bodies, hand.tip_local):
        xmat = data.xmat[b].reshape(3, 3)
        out.append(data.xpos[b] + xmat @ local)
    return np.stack(out)


def mano_wrist_pose(hand_demo, side, frame):
    """World pose [x, y, z, qw, qx, qy, qz] of the wrist measurement frame from the MANO record."""
    q = hand_demo.mano_quat[frame, 0]
    # Correspondence: R_mano = R_wrist @ A, so R_wrist = R_mano @ A^T.
    r = Rot.from_quat(q, scalar_first=True).as_matrix() @ MANO_AXES[side].T
    quat = Rot.from_matrix(r).as_quat(scalar_first=True)
    return np.concatenate((hand_demo.mano_trans[frame], quat))


def reference_keypoints(hand_demo, frames):
    """Human hand keypoints (F, 21, 3) in world, in the bench's keypoint order."""
    j = hand_demo.joints_m[frames][:, MANO_KEYPOINT_INDICES]
    return np.asarray(j, float)
