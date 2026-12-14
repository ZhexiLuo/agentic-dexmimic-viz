"""Grasp-aware target shaping for the right-hand card pinch.

The human pinches the card (o02_0055) across its 4.3 cm width: thumb on the +x edge, index and middle on the -x
edge straddling the thumb along the card length (z). The robot fingers are thicker and their contact points sit
elsewhere on the distal links, so the human keypoints alone give a weak, torque-producing two-point pinch. In the
object frame we shift the distal keypoints of the pinching fingers inward (squeeze, along x), along the card (z) to
form a tripod, and clamp their height (y) to the card mid-plane. The shift is ramped in while the card lies on the
table and released when it is set down.
"""
import numpy as np
from scipy.spatial.transform import Rotation as R

# keypoint rows (benchmark order): wrist 0, thumb 1-4, index 5-8, middle 9-12, ring 13-16, pinky 17-20
ROWS = {"thumb": [3, 4], "index": [7, 8], "middle": [11, 12], "ring": [15, 16]}


def squeeze_schedule(T, ramp_in=(0, 40), release=(782, 795)):
    """Per-frame scale: 0 -> 1 while grasping on the table, 1 -> 0 when the card is set down."""
    t = np.arange(T, dtype=float)
    a = np.clip((t - ramp_in[0]) / max(ramp_in[1] - ramp_in[0], 1), 0, 1)
    b = np.clip((release[1] - t) / max(release[1] - release[0], 1), 0, 1)
    return np.minimum(a, b)


def shape_targets(target, obj_pos, obj_quat, offsets, y_band=None, scale=None, anchor=False):
    """offsets: finger -> (dx, dy, dz) in the object frame (m); y_band: (lo, hi) clamp of the shifted keypoints.

    anchor: replace the shaped keypoints by their median object-frame position over the full-squeeze window, so the
    pinch stays rigid on the card while the human fingers re-adjust.
    """
    out = target.copy()
    T = len(target)
    scale = np.ones(T) if scale is None else scale
    anchors = {}
    if anchor:
        rows = [k for f in offsets for k in ROWS[f]]
        full = np.flatnonzero(scale >= 1)
        locs = np.stack([R.from_quat(obj_quat[t], scalar_first=True).inv().apply(target[t, rows] - obj_pos[t])
                         for t in full])
        med = np.median(locs, axis=0)
        i = 0
        for f, off in offsets.items():
            for k in ROWS[f]:
                a = med[i] + np.asarray(off)
                if y_band is not None:
                    a[1] = np.clip(a[1], *y_band)
                anchors[k] = a
                i += 1
    for t in range(T):
        c = scale[t]
        if c <= 0:
            continue
        Rr = R.from_quat(obj_quat[t], scalar_first=True)
        loc = Rr.inv().apply(out[t] - obj_pos[t])
        for finger, off in offsets.items():
            for k in ROWS[finger]:
                if anchor:
                    new = anchors[k]
                else:
                    new = loc[k] + np.asarray(off)
                    if y_band is not None:
                        new[1] = np.clip(new[1], *y_band)
                loc[k] = (1 - c) * loc[k] + c * new
        out[t] = Rr.apply(loc) + obj_pos[t]
    return out


# backwards-compatible helper used by early experiments
def squeeze_targets(target, obj_pos, obj_quat, delta_thumb=0.01, delta_fingers=0.01, min_y=None, frames=None,
                    scale=None):
    offs = {"thumb": (-delta_thumb, 0, 0), "index": (delta_fingers, 0, 0), "middle": (delta_fingers, 0, 0)}
    return shape_targets(target, obj_pos, obj_quat, offs, None if min_y is None else (min_y, 1.0), scale)
