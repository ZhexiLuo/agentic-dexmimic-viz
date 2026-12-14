"""Reference analysis: which hand touches which object, per frame, and the local grasp geometry.

Pure functions over an h2r_io task; used by the planner to build contact-aware IK targets.
"""

import numpy as np
import mujoco

from retarget_ik import quat_to_mat, FINGERS, PAD_POINTS


def object_surface_points(model, part):
    """All collision-mesh vertices of an object part, in the part body frame."""
    b = model.body("object_" + part).id
    pts = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != b or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = model.geom_dataid[g]
        v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
        pts.append(v @ quat_to_mat(model.geom_quat[g]).T + model.geom_pos[g])
    return np.concatenate(pts)


class ContactMap:
    """Per-frame, per-finger fingertip targets on an object surface, from the human trajectory."""

    def __init__(self, demo, model, parts, side, threshold=0.018, depth=0.002):
        self.T = len(demo.time_s)
        self.side = side
        pts = {p: object_surface_points(model, p) for p in parts}
        tips = np.asarray(demo.hands[side].joints_m)[:, 16:21]  # (T, 5, 3)
        self.target = np.full((self.T, 5, 3), np.nan)   # world pad target
        self.normal = np.zeros((self.T, 5, 3))
        self.part = np.full((self.T, 5), -1)
        self.dist = np.full((self.T, 5), np.inf)
        for t in range(self.T):
            poses = {p: demo.part_pose(p) for p in parts}
            world = {}
            for pi, p in enumerate(parts):
                pos, q = poses[p]
                world[pi] = pts[p] @ quat_to_mat(q[t]).T + pos[t]
            for f in range(5):
                best = (np.inf, -1, None)
                for pi in world:
                    d = np.linalg.norm(tips[t, f][None] - world[pi], axis=1)
                    k = int(np.argmin(d))
                    if d[k] < best[0]:
                        best = (d[k], pi, world[pi][k])
                self.dist[t, f] = best[0]
                if best[0] < threshold:
                    p_s = best[2]
                    n = p_s - tips[t, f]
                    n = n / (np.linalg.norm(n) + 1e-9)
                    self.target[t, f] = p_s + n * depth
                    self.normal[t, f] = n
                    self.part[t, f] = best[1]

    def flags(self, threshold=0.015, smooth=5):
        """Smoothed 0..1 contact weight per frame and finger."""
        g = (self.dist < threshold).astype(float)
        k = np.ones(smooth) / smooth
        pad = (smooth // 2, smooth - 1 - smooth // 2)
        return np.stack([np.convolve(np.pad(c, pad, mode="edge"), k, "valid") for c in g.T], 1)

    def targets(self, t):
        return self.target[t], self.normal[t]

    def press_gate(self, demo, min_speed=0.02):
        """(T, 5): 1 where the finger's object has started translating, held afterwards (hysteresis).

        The demo's fingers sit inside the object while a hand merely rests on it; pressing then shoves the object.
        A grip is only wanted once the object has to be carried.
        """
        T = len(demo.time_s)
        gate = np.zeros((T, 5))
        for part_i, part in enumerate(demo.part_order):
            pos, _ = demo.part_pose(part)
            v = np.linalg.norm(np.diff(pos, axis=0), axis=1) * demo.reference_hz
            started = np.maximum.accumulate(np.r_[0.0, v] > min_speed).astype(float)
            for f in range(5):
                mask = self.part[:, f] == part_i
                gate[:, f] = np.where(mask, started, gate[:, f])
        return gate
