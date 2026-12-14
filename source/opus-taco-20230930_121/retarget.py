"""Kinematic retargeting of a human HOI demonstration onto the Sharpa Wave hands.

The task scene is the physics model the evaluation runs, so its forward kinematics give the exact bodies the
bench scores: per hand the wrist measurement frame (the wrist body origin), 20 hand keypoint body origins and the
five fingertip points of the bench correspondence. For every reference frame the wrist body is placed at the MANO
wrist with the bench's wrist axis correspondence, and the 22 finger joints are solved by bounded least squares so
that the hand keypoints and fingertips follow the human hand. Restarts from random finger postures avoid the local
minimum of a straight hand when the tracking error stays high.
"""

import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

FINGERS = ("thumb", "index", "middle", "ring", "pinky")

# Bench correspondence (conf/evaluation/hands/sharpa_wave/correspondence.yaml): columns are the MANO x, y, z axes
# expressed in the wrist measurement frame.
MANO_AXES = {
    "right": np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]),
    "left": np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]]),
}
# MANO vertices of the fingertip pads and their robot counterparts (same file).
MANO_VERTICES = {"thumb": 766, "index": 327, "middle": 442, "ring": 578, "pinky": 694}
ROBOT_TIPS = {
    "thumb": ("{side}_thumb_fingertip", (0.001396, 0.0, 0.000319)),
    "index": ("{side}_index_fingertip", (0.003567, 0.0, -0.001245)),
    "middle": ("{side}_middle_fingertip", (0.003567, 0.0, -0.001245)),
    "ring": ("{side}_ring_fingertip", (0.003567, 0.0, -0.001245)),
    "pinky": ("{side}_pinky_fingertip", (0.003567, 0.0, -0.001245)),
}
# Keypoint body origins, base -> tip (conf/evaluation/hands/sharpa_wave/keypoints.yaml).
KEYPOINT_BODIES = {
    "thumb": ["{side}_thumb_MC", "{side}_thumb_PP", "{side}_thumb_DP", "{side}_thumb_fingertip"],
    "index": ["{side}_index_PP", "{side}_index_MP", "{side}_index_DP", "{side}_index_fingertip"],
    "middle": ["{side}_middle_PP", "{side}_middle_MP", "{side}_middle_DP", "{side}_middle_fingertip"],
    "ring": ["{side}_ring_PP", "{side}_ring_MP", "{side}_ring_DP", "{side}_ring_fingertip"],
    "pinky": ["{side}_pinky_PP", "{side}_pinky_MP", "{side}_pinky_DP", "{side}_pinky_fingertip"],
}
# MANO-21 indices of those keypoints in the same base -> tip order.
MANO_INDICES = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
TIP_MANO_INDICES = [4, 8, 12, 16, 20]


class HandModel:
    """MuJoCo kinematics of one hand of a task scene."""

    def __init__(self, model, side, finger_joints, wrist_joint):
        self.model = model
        self.side = side
        self.wrist_joint = wrist_joint
        self.qadr = int(model.joint(wrist_joint).qposadr[0])       # 7 columns of the free wrist joint
        self.wrist = model.body(f"{side}_hand_C_MC").id
        self.finger_joints = list(finger_joints)
        self.finger_qadr = np.array([int(model.joint(n).qposadr[0]) for n in self.finger_joints])
        self.lower = np.array([model.jnt_range[model.joint(n).id][0] for n in self.finger_joints])
        self.upper = np.array([model.jnt_range[model.joint(n).id][1] for n in self.finger_joints])
        self.kp_bodies = np.array([model.body(n.format(side=side)).id
                                   for finger in FINGERS for n in KEYPOINT_BODIES[finger]])
        self.tip_bodies = np.array([model.body(ROBOT_TIPS[f][0].format(side=side)).id for f in FINGERS])
        self.tip_local = np.array([ROBOT_TIPS[f][1] for f in FINGERS])

    def place(self, data, wrist_pose, finger_q):
        data.qpos[self.qadr:self.qadr + 7] = wrist_pose
        data.qpos[self.finger_qadr] = finger_q
        mujoco.mj_kinematics(self.model, data)

    def observe(self, data):
        """World hand keypoints (21, 3) [wrist frame origin, then base -> tip per finger] and fingertip points."""
        keypoints = np.empty((21, 3))
        keypoints[0] = data.xpos[self.wrist]
        keypoints[1:] = data.xpos[self.kp_bodies]
        tips = data.xpos[self.tip_bodies] + np.einsum("kij,kj->ki", data.xmat[self.tip_bodies].reshape(-1, 3, 3),
                                                      self.tip_local)
        return keypoints, tips


def wrist_pose_from_mano(side, position, quaternion_wxyz):
    """World wrist pose [x, y, z, qw, qx, qy, qz] of the wrist measurement frame for a MANO wrist pose."""
    # Columns of MANO_AXES are the MANO axes in the wrist frame, hence R_wrist = R_mano @ M^T.
    rotation = Rotation.from_quat(np.asarray(quaternion_wxyz, float), scalar_first=True).as_matrix() @ MANO_AXES[
        side].T
    return np.concatenate([np.asarray(position, float),
                           Rotation.from_matrix(rotation).as_quat(scalar_first=True)])


def solve_frame(hand, data, wrist_pose, target_keypoints, target_tips, initial, tip_weight=4.0,
                regularisation=0.004, previous=None, max_nfev=80):
    """Bounded least squares for the finger joints of one frame; the wrist pose is fixed."""
    scale = regularisation * np.sqrt(len(hand.finger_joints))

    def residual(q):
        hand.place(data, wrist_pose, q)
        keypoints, tips = hand.observe(data)
        parts = [(keypoints[1:] - target_keypoints[1:]).ravel(),
                 tip_weight * (tips - target_tips).ravel()]
        if previous is not None:
            parts.append(scale * (q - previous))
        return np.concatenate(parts)

    result = least_squares(residual, np.clip(initial, hand.lower, hand.upper), bounds=(hand.lower, hand.upper),
                           method="trf", xtol=1e-9, ftol=1e-9, gtol=1e-9, max_nfev=max_nfev)
    return result.x, float(2 * result.cost)


def frame_errors(hand, data, wrist_pose, q, target_keypoints, target_tips):
    hand.place(data, wrist_pose, q)
    keypoints, tips = hand.observe(data)
    return (float(np.linalg.norm(keypoints - target_keypoints, axis=1).mean()),
            float(np.linalg.norm(tips - target_tips, axis=1).mean()))


def solve_hand(hand, data, reference, restarts=6, seed=0, tolerance=0.02):
    """Per-frame IK of one hand over the whole reference.

    reference holds `keypoints` (T, 21, 3), `tips` (T, 5, 3), `wrist_position` (T, 3) and `wrist_quaternion`
    (T, 4, wxyz). A frame whose keypoint error exceeds `tolerance` is re-solved from random postures.
    """
    frames = len(reference["keypoints"])
    wrist = np.array([wrist_pose_from_mano(hand.side, p, w)
                      for p, w in zip(reference["wrist_position"], reference["wrist_quaternion"])])
    finger_q = np.zeros((frames, len(hand.finger_joints)))
    errors = np.zeros((frames, 2))
    rng = np.random.default_rng(seed)
    q = np.clip(np.zeros(len(hand.finger_joints)), hand.lower, hand.upper)
    for i in range(frames):
        target_kp, target_tips = reference["keypoints"][i], reference["tips"][i]
        q, _ = solve_frame(hand, data, wrist[i], target_kp, target_tips, q, previous=q)
        error = frame_errors(hand, data, wrist[i], q, target_kp, target_tips)
        if error[0] > tolerance:
            best = (error[0], q)
            for _ in range(restarts):
                start = rng.uniform(hand.lower, hand.upper)
                candidate, _ = solve_frame(hand, data, wrist[i], target_kp, target_tips, start)
                score = frame_errors(hand, data, wrist[i], candidate, target_kp, target_tips)[0]
                if score < best[0]:
                    best = (score, candidate)
            q = best[1]
            error = frame_errors(hand, data, wrist[i], q, target_kp, target_tips)
        finger_q[i], errors[i] = q, error
    return wrist, finger_q, errors


def load_scene(path):
    model = mujoco.MjModel.from_xml_path(str(path))
    return model, mujoco.MjData(model)
