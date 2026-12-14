"""Build the deployable motion plan for one task: per hand a wrist pose and finger joint trajectory at 30 Hz.

The plan is a pure kinematics computation inside the task scene the evaluation runs, so it is deterministic and needs
no training. The human demonstration is the only input besides the task's robot model.
"""

import numpy as np

from retarget import FINGERS, MANO_INDICES, MANO_VERTICES, HandModel, load_scene, solve_hand


def human_reference(task, side):
    """Human hand targets in the bench correspondence order."""
    hand = task.demo.hands[side]
    return {
        "keypoints": np.asarray(hand.joints_m, dtype=float)[:, MANO_INDICES],
        "tips": np.asarray(hand.vertices_m, dtype=float)[:, [MANO_VERTICES[f] for f in FINGERS]],
        "wrist_position": np.asarray(hand.mano_trans, dtype=float),
        "wrist_quaternion": np.asarray(hand.mano_quat, dtype=float)[:, 0],
    }


FLEXION_MARKERS = ("MCP_FE", "PIP", "DIP", "CMC_FE", "IP")


def squeeze_profile(frames, segments, ramp=3):
    """Smooth per-frame flexion offset (T,) from (start, stop, amount) segments."""
    amount = np.zeros(frames)
    weight = np.zeros(frames)
    for start, stop, value in segments:
        piece = np.zeros(frames)
        for i in range(max(start, 0), min(stop, frames)):
            piece[i] = min(1.0, (i - start + 1) / ramp, (stop - i) / ramp)
        amount += np.clip(piece, 0.0, 1.0) * value
        weight = np.maximum(weight, np.clip(piece, 0.0, 1.0))
    return amount


def squeeze(hand, finger_q, segments):
    """Add a grasp squeeze: extra flexion of every flexion joint of one hand over given frame segments.

    The robot pads are thicker than human fingers, so the retargeted hand grazes the object instead of holding it.
    Pressing the flexion joints slightly past the retargeted posture closes the grip; a negative amount opens it, so
    the pads do not drag the object while the hand approaches.
    """
    if not segments:
        return finger_q
    amount = squeeze_profile(len(finger_q), segments)
    if not np.any(amount):
        return finger_q
    mask = np.array([1.0 if any(m in name for m in FLEXION_MARKERS) else 0.0 for name in hand.finger_joints])
    adjusted = finger_q + amount[:, None] * mask[None, :]
    return np.clip(adjusted, hand.lower, hand.upper)


def build_plan(task, verbose=True, grasp=None):
    """{side: {'wrist': (T, 7), 'finger_q': (T, J), 'finger_joints': [...], 'errors': (T, 2)}} for the task hands."""
    semantics = task.robot.semantics
    model, data = load_scene(task.path / "scene.xml")
    plan = {"time_s": np.asarray(task.demo.time_s, dtype=float), "hands": {}}
    for side in task.hand_sides:
        finger_joints = list(semantics["hands"][side]["fingers"]["joints"])
        hand = HandModel(model, side, finger_joints, semantics["hands"][side]["arm"]["joints"][0])
        reference = human_reference(task, side)
        wrist, finger_q, errors = solve_hand(hand, data, reference)
        if grasp and grasp.get("side") == side and grasp.get("segments"):
            finger_q = squeeze(hand, finger_q, grasp["segments"])
        plan["hands"][side] = {"wrist": wrist, "finger_q": finger_q, "finger_joints": finger_joints,
                               "errors": errors, "reference": reference}
        if verbose:
            print(f"[plan] {side}: {len(wrist)} frames, keypoint error {100 * errors[:, 0].mean():.2f} cm "
                  f"(max {100 * errors[:, 0].max():.2f}), fingertip {100 * errors[:, 1].mean():.2f} cm "
                  f"(max {100 * errors[:, 1].max():.2f})", flush=True)
    return plan
