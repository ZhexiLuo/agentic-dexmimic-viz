"""Object-aware grasp targets for the plate rim pinch.

The human pinches the plate rim: thumb and index on top of the rim, middle/ring/pinky under it. Motion-capture
noise puts the human fingertips inside the rim wall, so the robot fingertip targets are moved, in the plate frame,
just above the rim's upper surface (top fingers) or just below its lower surface (bottom fingers). Bottom fingers
stay outside the rim radius until they are below the rim, so they slide in from the side instead of landing on top.
"""
import numpy as np
import trimesh

from plan import quat_mat

TOP = (0, 1)        # thumb, index
BOTTOM = (2, 3, 4)  # middle, ring, pinky
TIP_KP = (4, 8, 12, 16, 20)


class RimProfile:
    def __init__(self, mesh_path, up_axis=1):
        V = np.asarray(trimesh.load(mesh_path, force="mesh").vertices)
        self.up = up_axis
        self.plane = [i for i in range(3) if i != up_axis]
        top = V[V[:, up_axis] > V[:, up_axis].max() - 0.006][:, self.plane]
        A = np.c_[2 * top, np.ones(len(top))]
        c = np.linalg.lstsq(A, (top ** 2).sum(1), rcond=None)[0]
        self.center = c[:2]
        self.rim_r = float(np.sqrt(c[2] + self.center @ self.center))
        r = np.linalg.norm(V[:, self.plane] - self.center, axis=1)
        self.bins = np.arange(0.0, r.max() + 0.005, 0.005)
        lo, hi = [], []
        for b in self.bins:
            s = (r >= b) & (r < b + 0.005)
            lo.append(V[s, up_axis].min() if s.any() else np.nan)
            hi.append(V[s, up_axis].max() if s.any() else np.nan)
        lo, hi = np.array(lo), np.array(hi)
        # the lower surface of the rim (ignore the flat base touching y=0)
        self.lower = np.maximum.accumulate(np.nan_to_num(np.where(lo > 0.003, lo, np.nan), nan=0.0))
        self.upper = np.maximum.accumulate(np.nan_to_num(hi, nan=0.0))
        self.r_max = float(r.max())

    def lo(self, r):
        return np.interp(r, self.bins + 0.0025, self.lower)

    def hi(self, r):
        return np.interp(r, self.bins + 0.0025, self.upper)

    def to_cyl(self, L):
        p = L[..., self.plane] - self.center
        r = np.linalg.norm(p, axis=-1)
        return r, p / np.maximum(r, 1e-9)[..., None], L[..., self.up]

    def from_cyl(self, r, u, y):
        L = np.zeros(u.shape[:-1] + (3,))
        L[..., self.plane] = self.center + u * r[..., None]
        L[..., self.up] = y
        return L


def grasp_targets(H, pos, quat, contact, prof, r_in=(0.125, 0.142), r_top=None, top_off=0.008, bot_off=0.008,
                  out_r=None, smooth=5):
    """H (T,21,3) human keypoints; contact (T,5) per-finger 0..1. Returns modified keypoints (T,21,3)."""
    T = len(H)
    out_r = prof.r_max + 0.02 if out_r is None else out_r
    Hn = H.copy()
    deltas = np.zeros((T, 5, 3))
    for t in range(T):
        R = quat_mat(quat[t])
        L = (H[t] - pos[t]) @ R
        for f in range(5):
            k = TIP_KP[f]
            r, u, y = prof.to_cyl(L[k])
            rt = np.clip(r, *(r_top if (f in TOP and r_top) else r_in))
            if f in TOP:
                yt = prof.hi(rt) + top_off
                rr, yy = rt, max(y, yt) if contact[t, f] < 0.5 else yt
            else:
                yt = prof.lo(rt) - bot_off
                if contact[t, f] < 0.5 and y > yt + 0.004:  # approaching above the underside: stay outside the rim
                    rr, yy = max(r, out_r), y
                else:
                    rr, yy = rt, yt
            newL = prof.from_cyl(np.array(rr), u, np.array(yy))
            deltas[t, f] = (newL - L[k]) @ R.T * contact[t, f]
    # smooth deltas over time
    if smooth > 1:
        pad = smooth // 2
        ker = np.ones(smooth) / smooth
        dp = np.pad(deltas, ((pad, pad), (0, 0), (0, 0)), mode="edge")
        deltas = np.stack([np.stack([np.convolve(dp[:, f, i], ker, mode="valid") for i in range(3)], -1)
                           for f in range(5)], 1)
    for f in range(5):
        k = TIP_KP[f]
        Hn[:, k] += deltas[:, f]
        Hn[:, k - 1] += 0.6 * deltas[:, f]
        Hn[:, k - 2] += 0.25 * deltas[:, f]
    return Hn
