"""Grasp tightening: ramped flexion offsets on finger joints during the reference contact window."""
import numpy as np

FLEX = {"thumb": ["thumb_CMC_FE", "thumb_MCP_FE", "thumb_IP"],
        "index": ["index_MCP_FE", "index_PIP", "index_DIP"],
        "middle": ["middle_MCP_FE", "middle_PIP", "middle_DIP"],
        "ring": ["ring_MCP_FE", "ring_PIP", "ring_DIP"],
        "pinky": ["pinky_MCP_FE", "pinky_PIP", "pinky_DIP"]}


def window(T, on0, on1, off0, off1):
    f = np.arange(T, dtype=float)
    w = np.clip((f - on0) / max(on1 - on0, 1e-6), 0, 1) * np.clip((off1 - f) / max(off1 - off0, 1e-6), 0, 1)
    return w


def finger_offsets(side, finger_joints, T, win, gains):
    """gains: {finger: (g_mcp, g_pip, g_dip)} radians at full grasp."""
    off = np.zeros((T, len(finger_joints)))
    for finger, g in gains.items():
        for jn, gj in zip(FLEX[finger], g):
            off[:, finger_joints.index(f"{side}_{jn}")] = gj * win
    return off
