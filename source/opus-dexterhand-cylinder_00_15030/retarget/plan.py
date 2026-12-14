"""Reference reading and hand-only IK that produces per-frame targets for the Sharpa Wave hand.

The planner never steps physics.  It reads the demonstration, expresses the human keypoints in the
robot's wrist measurement frame through the bench correspondence, and solves each finger
independently against the four reference keypoints of that finger.
"""

import numpy as np

import h2r_io
from h2r_io.files import sha256  # noqa: F401  (kept for callers that bind a controller record)

# MANO keypoint order the bench scores: wrist, then thumb, index, middle, ring, pinky.
# Each finger contributes (base joint, middle joint, distal joint, fingertip) of the human hand.
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)

# Correspondence sealed in conf/evaluation/hands/sharpa_wave/correspondence.yaml: the columns are
# the MANO x, y and z axes expressed in the wrist measurement frame.
WRIST_AXES_IN_WRIST_FRAME = {
    "left": np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]]),
    "right": np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]),
}

# Finger keypoint bodies, base to tip (conf/evaluation/hands/sharpa_wave/keypoints.yaml).
FINGER_KEYPOINTS = {
    "thumb": ("MC", "PP", "DP", "fingertip"),
    "index": ("PP", "MP", "DP", "fingertip"),
    "middle": ("PP", "MP", "DP", "fingertip"),
    "ring": ("PP", "MP", "DP", "fingertip"),
    "pinky": ("PP", "MP", "DP", "fingertip"),
}

# Finger joint names, in the order the robot model lists them.
FINGER_JOINTS = {
    "thumb": ("thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP"),
    "index": ("index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP"),
    "middle": ("middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP"),
    "ring": ("ring_MCP_FE", "ring_MCP_AA", "ring_PIP", "ring_DIP"),
    "pinky": ("pinky_CMC", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP"),
}


def keypoint_bodies(side):
    bodies = []
    for finger, parts in FINGER_KEYPOINTS.items():
        bodies.extend(f"{side}_{finger}_{part}" for part in parts)
    return bodies


def human_keypoints(demo, side):
    """(T, 21, 3) world positions in wrist, thumb..pinky order, and the wrist poses (T,3)/(T,4)."""
    joints = np.asarray(demo.hands[side].joints_m, dtype=float)
    if joints.shape[1] != 21:
        raise ValueError(f"expected 21 MANO points, got {joints.shape}")
    keypoints = joints[:, MANO_KEYPOINT_INDICES]
    quat = np.asarray(demo.hands[side].mano_quat[:, 0], dtype=float)
    return keypoints, joints[:, 0].copy(), quat


def wrist_rotations(mano_quat, side):
    from .kinematics import quat_to_matrix

    axes = WRIST_AXES_IN_WRIST_FRAME[side]
    # R_wrist = R_mano * M^T, with the columns of M the MANO axes in the wrist frame.
    return quat_to_matrix(mano_quat) @ axes.T


def make_chain(model, side):
    from .kinematics import HandChain

    return HandChain(model, f"{side}_hand_C_MC", np.zeros(3), np.eye(3))


def solve_hand(model, reference, side, iterations=30):
    """Per-frame finger joints tracking the reference keypoints in the wrist frame.

    ``reference`` is a dict with ``keypoints`` (T,21,3), ``wrist_pos`` (T,3) and ``wrist_rot``
    (T,3,3).  Returns ``q`` (T, n_joints_of_chain) and the residual distances (T,21).
    """
    from .kinematics import FingerIk

    chain = make_chain(model, side)
    rot = np.asarray(reference["wrist_rot"], dtype=float)
    local = np.einsum("tji,tkj->tki", rot, np.asarray(reference["keypoints"]) - np.asarray(reference["wrist_pos"])[:, None, :])
    frames = local.shape[0]
    q = np.zeros((frames, len(chain.joint_names)))
    start = 1
    for finger, parts in FINGER_KEYPOINTS.items():
        names = [f"{side}_{finger}_{part}" for part in parts]
        joints = [f"{side}_{name}" for name in FINGER_JOINTS[finger]]
        lower = [chain.joint_limits[name][0] for name in joints]
        upper = [chain.joint_limits[name][1] for name in joints]
        solver = FingerIk(chain, joints, names, lower, upper, iterations=iterations)
        solved = solver.solve(local[:, start:start + 4], np.eye(3))
        for column, name in enumerate(joints):
            q[:, chain.joint_names.index(name)] = solved[:, column]
        start += 4
    q = smooth_joint_track(q, window=5)
    position, _ = chain.forward(q, np.zeros((frames, 3)), np.broadcast_to(np.eye(3), (frames, 3, 3)))
    predicted = np.stack([position[:, chain.body_index(n), :] for n in keypoint_bodies(side)], axis=1)
    residual = np.linalg.norm(predicted - local[:, 1:], axis=-1)
    return q, residual


def smooth_joint_track(q, window=5):
    """Moving average that keeps the endpoints; contact-free finger tracks only need de-jitter."""
    if window <= 1:
        return q
    pad = window // 2
    padded = np.pad(q, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(window) / window
    return np.stack([np.convolve(padded[:, i], kernel, mode="valid") for i in range(q.shape[1])], axis=1)


def load_reference(task_path, side):
    task = h2r_io.load_task(task_path)
    keypoints, wrist_pos, quat = human_keypoints(task.demo, side)
    return {"task": task, "keypoints": keypoints, "wrist_pos": wrist_pos,
            "wrist_rot": wrist_rotations(quat, side), "quat": quat}
