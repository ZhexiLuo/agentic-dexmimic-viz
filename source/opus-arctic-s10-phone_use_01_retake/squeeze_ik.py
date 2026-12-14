"""Squeeze IK: re-solve the keypoint IK with fingertip targets pushed into the object.

The phone is a thin slab per part. For every reference frame and fingertip that touches a part (human fingertip
within `on_m` of its collision mesh), the fingertip target is moved by `depth_m` (scaled by a contact weight) along
the inward normal of the slab's thin axis, i.e. towards the part's mid-plane. Opposing fingers (thumb vs. index on
the two faces) are therefore commanded through the object; contact stops them at the surface and the finger
position servos convert the residual into a pinch force. The other 16 keypoints keep their human targets.
"""

import numpy as np
import mujoco

from keypoint_ik import HandIK, TIP_INDICES
from grasp_squeeze import object_vertices

PARTS = ("object_bottom", "object_top")


def slab_frames(model):
    """Per part: centroid and unit thin axis (smallest PCA extent) in the part frame, plus vertices."""
    out = {}
    for name, v in object_vertices(model).items():
        c = v.mean(0)
        _, _, vt = np.linalg.svd(v - c, full_matrices=False)
        out[name] = (c, vt[2], v)
    return out


def squeezed_targets(model, ref, side, depth_m=0.012, on_m=0.02, off_m=0.035, parts_weight=None):
    frames = slab_frames(model)
    kp = ref[f"hand_{side}_keypoints_m"].copy()
    T = len(kp)
    weight = np.zeros((T, 5))
    for t in range(T):
        for fi, ki in enumerate(TIP_INDICES):
            tip = kp[t, ki]
            best = None
            for pi, part in enumerate(PARTS):
                c, axis, verts = frames[part]
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, ref["poses"][t, pi, 3:])
                R = R.reshape(3, 3)
                local = R.T @ (tip - ref["poses"][t, pi, :3])
                d = np.linalg.norm(verts - local, axis=1).min()
                if best is None or d < best[0]:
                    h = np.dot(local - c, axis)
                    n_world = R @ (-np.sign(h) * axis)
                    best = (d, n_world)
            d, n = best
            w = float(np.clip((off_m - d) / (off_m - on_m), 0, 1))
            weight[t, fi] = w
            kp[t, ki] = tip + depth_m * w * n
    return kp, weight


def solve(model, plan_qpos, ref, sides, finger_joints, depth_m=0.012, iters=15, on_m=0.02, off_m=0.035):
    out = plan_qpos.copy()
    weights = {}
    for s in sides:
        dm = depth_m[s] if isinstance(depth_m, dict) else depth_m
        targets, w = squeezed_targets(model, ref, s, depth_m=dm, on_m=on_m, off_m=off_m)
        weights[s] = w
        ik = HandIK(model, s, finger_joints[s])
        # Keep the wrist where the kinematic fit put it: only the fingers squeeze.
        q = plan_qpos[0].copy()
        for t in range(len(out)):
            q[ik.wq:ik.wq + 7] = plan_qpos[t, ik.wq:ik.wq + 7]
            if w[t].max() == 0:
                q[ik.fq] = plan_qpos[t, ik.fq]
                out[t, ik.fq] = plan_qpos[t, ik.fq]
                continue
            q = ik.solve(q, targets[t], iters=iters, reg=plan_qpos[t], reg_weight=1e-3, fix_wrist=True)
            out[t, ik.fq] = q[ik.fq]
            out[t, ik.wq:ik.wq + 7] = plan_qpos[t, ik.wq:ik.wq + 7]
    return out, weights
