"""Grasp shaping: extra flexion commanded on the joints that close each finger, ramped by the demo's contact flags.

The commanded targets press the pads into the object; the object's contact stops the finger, so the resulting
normal force (and thus friction) grows while the finger positions stay at the object's surface.
"""

import numpy as np

FLEX_JOINTS = {
    "thumb": ["thumb_CMC_FE", "thumb_MCP_FE", "thumb_IP"],
    "index": ["index_MCP_FE", "index_PIP", "index_DIP"],
    "middle": ["middle_MCP_FE", "middle_PIP", "middle_DIP"],
    "ring": ["ring_MCP_FE", "ring_PIP", "ring_DIP"],
    "pinky": ["pinky_MCP_FE", "pinky_PIP", "pinky_DIP"],
}
FINGER_ORDER = ("thumb", "index", "middle", "ring", "pinky")


def squeeze_series(hand_model, side, contact_flags, amount, min_flag=0.5):
    """(T, n_fingers_of_hand) additive finger-joint offsets, one column per finger joint of the hand."""
    T = len(contact_flags)
    out = np.zeros((T, len(hand_model.finger_names)))
    for f, finger in enumerate(FINGER_ORDER):
        active = np.where(contact_flags[:, f] >= min_flag, contact_flags[:, f], 0.0)
        for joint in FLEX_JOINTS[finger]:
            name = side + "_" + joint
            if name in hand_model.finger_names:
                out[:, hand_model.finger_names.index(name)] += amount * active
    return out
