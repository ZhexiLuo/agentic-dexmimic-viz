"""Grasp shaping on top of the keypoint IK plan: a bimanual end-face squeeze.

In the reference, the four fingers of each hand rest on one end face of the board and the two hands carry it by
compressing it lengthwise. The robot copies this by offsetting each wrist *target* (not the scored pose) towards
the board centre along the reference long axis while the hands carry the board. The pose servo converts the
offset into a compressive force, and friction on the end faces lifts and turns the board. The fingers keep their
retargeted joint angles, so the scored keypoints stay close to the human hand.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def squeeze_profile(n, on=(4, 10), off=(40, 48)):
    """Squeeze weight per 30 Hz frame: ramp up over `on`, hold, ramp down over `off` (frame indices)."""
    f = np.arange(n, dtype=float)
    up = smoothstep((f - on[0]) / max(on[1] - on[0], 1e-9))
    down = 1.0 - smoothstep((f - off[0]) / max(off[1] - off[0], 1e-9))
    return up * down


def squeeze_offsets(obj_pose, wrist_pos, depth_m, profile, lift_m=0.0, horizontal=True):
    """World offset (T,3) for one wrist: towards the board centre along the board long axis (local x)."""
    rot = R.from_quat(obj_pose[:, 3:], scalar_first=True)
    axis = rot.apply([1.0, 0.0, 0.0])
    side = np.sign(np.einsum("ij,ij->i", wrist_pos - obj_pose[:, :3], axis))
    direction = -side[:, None] * axis
    if horizontal:
        direction[:, 2] = 0.0
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    off = depth_m * profile[:, None] * direction
    off[:, 2] += lift_m * profile
    return off
