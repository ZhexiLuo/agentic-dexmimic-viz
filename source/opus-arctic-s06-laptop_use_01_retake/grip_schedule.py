"""Contact-gated grip schedule from the human demo.

Each part of the laptop is approximated by its collision-mesh bounding box in the part frame. For every frame and every
finger, the human fingertip (and the distal keypoint) distance to the nearest part box at the reference object pose
decides whether that finger is in contact. The schedule (T, 5) in [0, 1] is smoothed in time and used online to add
flexion to the contacting fingers (squeeze), which turns the kinematic retarget into a force-producing grasp.
"""

import mujoco
import numpy as np

from retarget_ik import human_keypoints

FINGER_KEYPOINTS = [(3, 4), (7, 8), (11, 12), (15, 16), (19, 20)]   # (distal, tip) per finger in benchmark order


def quat_to_mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def part_boxes(model, parts=("bottom", "top")):
    boxes = {}
    for part in parts:
        vs = []
        for gi in range(model.ngeom):
            if model.geom(gi).name.startswith(part + "_collision"):
                mid = model.geom_dataid[gi]
                a = model.mesh_vertadr[mid]
                v = model.mesh_vert[a:a + model.mesh_vertnum[mid]]
                vs.append(v @ quat_to_mat(model.geom_quat[gi]).T + model.geom_pos[gi])
        v = np.concatenate(vs)
        boxes[part] = (v.min(0), v.max(0))
    return boxes


def box_distance(p, lo, hi):
    d = np.maximum(np.maximum(lo - p, p - hi), 0.0)
    return np.linalg.norm(d, axis=-1)


def schedule(model, demo, side, on_m=0.02, off_m=0.035, smooth_frames=3):
    boxes = part_boxes(model)
    kp = human_keypoints(demo, side)
    T = len(kp)
    dist = np.full((T, 5), np.inf)
    for part, (lo, hi) in boxes.items():
        pos, quat = demo.part_pose(part)
        for t in range(T):
            R = quat_to_mat(quat[t])
            for f, idx in enumerate(FINGER_KEYPOINTS):
                local = (kp[t, list(idx)] - pos[t]) @ R
                dist[t, f] = min(dist[t, f], box_distance(local, lo, hi).min())
    # hysteresis
    g = np.zeros((T, 5))
    state = np.zeros(5, bool)
    for t in range(T):
        state = np.where(dist[t] < on_m, True, np.where(dist[t] > off_m, False, state))
        g[t] = state
    if smooth_frames > 0:
        k = np.ones(2 * smooth_frames + 1) / (2 * smooth_frames + 1)
        g = np.stack([np.convolve(np.pad(g[:, f], smooth_frames, mode="edge"), k, mode="valid") for f in range(5)], 1)
    return g, dist
