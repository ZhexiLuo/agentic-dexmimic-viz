"""Contact-aware keypoint targets: fingertips of the human hand that touch an object are re-targeted to a point
`depth` inside the object surface (along the surface normal), so position-servoed fingers press on the object.
Distal keypoints of the same finger move with the tip (1/3, 2/3, 1 of the shift)."""
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

from retarget import FINGER_KP


class ObjectSurface:
    def __init__(self, mesh_path, n=40000):
        mesh = trimesh.load(str(mesh_path), force="mesh")
        pts, faces = trimesh.sample.sample_surface_even(mesh, n, seed=0)
        self.pts, self.normals = pts, mesh.face_normals[faces]
        self.tree = cKDTree(pts)

    def query(self, p_local):
        d, i = self.tree.query(p_local)
        s, n = self.pts[i], self.normals[i]
        signed = np.einsum("...k,...k->...", p_local - s, n)
        return s, n, signed


def contact_targets(hk, obj_pos, obj_quat_wxyz, surface, win, depth, contact_dist=0.02,
                    fingers=("thumb", "index", "middle", "ring", "pinky"), min_frames=4):
    """hk: (T,21,3) human keypoints; obj pose (T,3),(T,4); win: (T,) ramp in [0,1]. Returns new (T,21,3) and mask."""
    T = len(hk)
    out = hk.copy()
    rot = R.from_quat(np.asarray(obj_quat_wxyz)[:, [1, 2, 3, 0]])
    mask = np.zeros((T, 5), bool)
    shifts = np.zeros((T, 5, 3))
    for t in range(T):
        for j, f in enumerate(fingers):
            tip = hk[t, FINGER_KP[f][3]]
            loc = rot[t].inv().apply(tip - obj_pos[t])
            s, n, signed = surface.query(loc)
            if (signed < contact_dist or contact_dist <= 0) and win[t] > 0:
                mask[t, j] = True
                goal = rot[t].apply(s - n * depth) + obj_pos[t]
                shifts[t, j] = (goal - tip) * win[t]
    # remove short flickers and smooth shifts over time
    for j in range(len(fingers)):
        m = mask[:, j].copy()
        for t in range(T):
            lo, hi = max(0, t - min_frames), min(T, t + min_frames + 1)
            m[t] = mask[lo:hi, j].mean() > 0.5
        k = np.ones(5) / 5
        sh = shifts[:, j] * m[:, None]
        sh = np.stack([np.convolve(np.pad(sh[:, a], 2, mode="edge"), k, mode="valid") for a in range(3)], -1)
        f = fingers[j]
        for kk, frac in zip(FINGER_KP[f][1:], (1 / 3, 2 / 3, 1.0)):
            out[:, kk] = hk[:, kk] + frac * sh
        mask[:, j] = m
    return out, mask
