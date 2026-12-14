"""Keypoint IK retargeting of MANO-21 human hands onto the Sharpa Wave robot hands.

For every 30 Hz reference frame and every participating hand, solves a bounded least-squares problem over
the wrist world pose (position + rotation vector) and the 22 finger joints so that the robot's 21 scored
keypoints (wrist frame origin + 20 finger body origins, the benchmark correspondence) match the human
MANO keypoints. Frames are warm-started from the previous solution and regularized for temporal smoothness.
"""

import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

# MANO stores wrist, index, middle, pinky, ring, thumb joints then 5 tips; reorder to wrist + thumb..pinky.
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
KEYPOINT_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
MANO_AXES_IN_WRIST = {"right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
                      "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)}
TIP_IDX = [4, 8, 12, 16, 20]


def human_keypoints(demo, side):
    return np.asarray(demo.hands[side].joints_m)[:, MANO_KEYPOINT_INDICES]


def human_wrist_rotation(demo, side):
    q = np.asarray(demo.hands[side].mano_quat)[:, 0]  # wxyz
    rm = R.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
    return rm @ MANO_AXES_IN_WRIST[side].T  # wrist frame rotation with R_w @ axes = R_mano


class HandKinematics:
    def __init__(self, model, side, semantics):
        self.m = model
        self.d = mujoco.MjData(model)
        self.side = side
        hand = semantics["hands"][side]
        wj = model.joint(hand["arm"]["joints"][0])
        self.wrist_qadr = int(model.jnt_qposadr[wj.id])
        self.fingers = hand["fingers"]["joints"]
        self.fadr = np.array([model.jnt_qposadr[model.joint(n).id] for n in self.fingers])
        self.lo = np.array([model.jnt_range[model.joint(n).id][0] for n in self.fingers])
        self.hi = np.array([model.jnt_range[model.joint(n).id][1] for n in self.fingers])
        self.wrist_body = model.body(hand["wrist_body"]).id
        self.kp_bodies = [self.wrist_body] + [model.body(f"{side}_{b}").id
                                              for f in KEYPOINT_BODIES.values() for b in f]

    def set(self, pos, rotvec, q):
        d = self.d
        d.qpos[self.wrist_qadr:self.wrist_qadr + 3] = pos
        w = R.from_rotvec(rotvec).as_quat()
        d.qpos[self.wrist_qadr + 3:self.wrist_qadr + 7] = [w[3], w[0], w[1], w[2]]
        d.qpos[self.fadr] = q
        mujoco.mj_kinematics(self.m, d)

    def keypoints(self, pos, rotvec, q):
        self.set(pos, rotvec, q)
        return self.d.xpos[self.kp_bodies].copy()


def retarget_hand(model, semantics, demo, side, w_tip=2.0, w_smooth=0.3, w_rot=0.02, verbose=False):
    kin = HandKinematics(model, side, semantics)
    target = human_keypoints(demo, side)
    Rw = human_wrist_rotation(demo, side)
    T = len(target)
    nf = len(kin.fingers)
    weights = np.ones(21)
    weights[TIP_IDX] = w_tip
    weights[0] = 2.0
    out_pos = np.zeros((T, 3)); out_rv = np.zeros((T, 3)); out_q = np.zeros((T, nf))
    x_prev = None
    q0 = np.clip(np.zeros(nf), kin.lo, kin.hi)
    for t in range(T):
        rv_h = R.from_matrix(Rw[t]).as_rotvec()
        if x_prev is None:
            x0 = np.concatenate([target[t, 0], rv_h, q0])
        else:
            x0 = x_prev.copy()
            # keep rotation vector continuous relative to previous
        lo = np.concatenate([-np.inf * np.ones(6), kin.lo])
        hi = np.concatenate([np.inf * np.ones(6), kin.hi])
        x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)

        def resid(x):
            kp = kin.keypoints(x[:3], x[3:6], x[6:])
            r = ((kp - target[t]) * weights[:, None]).ravel()
            rr = [r]
            # mild prior on wrist orientation toward human wrist orientation
            dR = (R.from_rotvec(x[3:6]) * R.from_matrix(Rw[t]).inv()).as_rotvec()
            rr.append(w_rot * dR)
            if x_prev is not None:
                rr.append(w_smooth * 0.05 * (x[6:] - x_prev[6:]))
                rr.append(w_smooth * 0.05 * (x[3:6] - x_prev[3:6]))
            else:
                rr.append(0.002 * x[6:])
            return np.concatenate(rr)

        sol = least_squares(resid, x0, bounds=(lo, hi), method="trf", x_scale="jac",
                            max_nfev=200 if t == 0 else 60, diff_step=1e-6)
        x = sol.x
        x_prev = x
        out_pos[t], out_rv[t], out_q[t] = x[:3], x[3:6], x[6:]
        if verbose and t % 30 == 0:
            kp = kin.keypoints(x[:3], x[3:6], x[6:])
            e = np.linalg.norm(kp - target[t], axis=1)
            print(side, t, f"kp {e.mean():.4f} tip {e[TIP_IDX].mean():.4f}", flush=True)
    quat = R.from_rotvec(out_rv).as_quat()[:, [3, 0, 1, 2]]
    # continuity of quaternion sign
    for t in range(1, T):
        if np.dot(quat[t], quat[t - 1]) < 0:
            quat[t] = -quat[t]
    return {"pos": out_pos, "quat": quat, "q": out_q, "joints": kin.fingers}


def keypoint_errors(model, semantics, demo, side, plan):
    kin = HandKinematics(model, side, semantics)
    target = human_keypoints(demo, side)
    kp_e, tip_e = [], []
    for t in range(len(target)):
        rv = R.from_quat(plan["quat"][t][[1, 2, 3, 0]]).as_rotvec()
        kp = kin.keypoints(plan["pos"][t], rv, plan["q"][t])
        e = np.linalg.norm(kp - target[t], axis=1)
        kp_e.append(e.mean()); tip_e.append(e[TIP_IDX].mean())
    return np.array(kp_e), np.array(tip_e)


# ---------------------------------------------------------------------------------------------------------------
# Contact-aware retargeting: fingertip pads placed on the stick surface where the human fingertip touches it.

PAD_POINTS = {"thumb": [0.001396, 0.0, 0.000319], "index": [0.003567, 0.0, -0.001245],
              "middle": [0.003567, 0.0, -0.001245], "ring": [0.003567, 0.0, -0.001245],
              "pinky": [0.003567, 0.0, -0.001245]}
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def stick_axes(demo, half_len=(-0.067, 0.081)):
    """Per part: (T,3) origin, (T,3) unit axis (local +z)."""
    out = {}
    for p in demo.part_order:
        pos, q = demo.part_pose(p)
        ax = R.from_quat(np.asarray(q)[:, [1, 2, 3, 0]]).apply([0, 0, 1])
        out[p] = (np.asarray(pos), ax)
    return out


MANO_PAD_VERTICES = (766, 327, 442, 578, 694)


def human_pads(demo, side):
    return np.asarray(demo.hands[side].vertices_m)[:, list(MANO_PAD_VERTICES)]


def contact_schedule(demo, side, axes, radius=0.008, on=0.015, lo=-0.06, hi=0.075):
    """(T, 5) part index or -1 per fingertip, from the human fingertip pad distance to each stick axis."""
    kp = human_pads(demo, side)
    parts = list(axes)
    T = len(kp)
    sched = -np.ones((T, 5), int)
    for t in range(T):
        for f in range(5):
            best, bd = -1, on
            for k, p in enumerate(parts):
                o, a = axes[p][0][t], axes[p][1][t]
                rel = kp[t, f] - o
                s = rel @ a
                if lo < s < hi:
                    dd = np.linalg.norm(rel - s * a[None] if rel.ndim > 1 else rel - s * a)
                    if dd < bd:
                        best, bd = k, dd
            sched[t, f] = best
    # remove contact blips shorter than 4 frames
    for f in range(5):
        col = sched[:, f]
        t = 0
        while t < T:
            u = t
            while u < T and col[u] == col[t]:
                u += 1
            if u - t < 4 and col[t] >= 0:
                col[t:u] = -1
            t = u
    return sched


def retarget_hand_contact(model, semantics, demo, side, sched, axes, depth=0.002, radius=0.008, w_contact=4.0,
                          w_kp=1.0, w_clear=3.0, clear=0.016, verbose=False, init=None):
    kin = HandKinematics(model, side, semantics)
    tip_bodies = [model.body(f"{side}_{f}_fingertip").id for f in FINGERS]
    pads = np.array([PAD_POINTS[f] for f in FINGERS])
    clear_bodies = [model.body(f"{side}_{f}_{b}").id for f in ("index", "middle", "ring", "pinky") for b in ("MP", "DP")] + \
                   [model.body(f"{side}_thumb_DP").id, model.body(f"{side}_thumb_PP").id]
    target = human_keypoints(demo, side)
    Rw = human_wrist_rotation(demo, side)
    parts = list(axes)
    T = len(target)
    nf = len(kin.fingers)
    weights = np.ones(21) * w_kp
    weights[0] = 2.0
    out_pos = np.zeros((T, 3)); out_rv = np.zeros((T, 3)); out_q = np.zeros((T, nf))
    x_prev = None
    lo = np.concatenate([-np.inf * np.ones(6), kin.lo]); hi = np.concatenate([np.inf * np.ones(6), kin.hi])
    htips = human_pads(demo, side)
    for t in range(T):
        if x_prev is None:
            if init is not None:
                x0 = np.concatenate([init["pos"][0], R.from_quat(init["quat"][0][[1, 2, 3, 0]]).as_rotvec(), init["q"][0]])
            else:
                x0 = np.concatenate([target[t, 0], R.from_matrix(Rw[t]).as_rotvec(), np.zeros(nf)])
        else:
            x0 = x_prev.copy()
        x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
        # contact targets
        ctarg = []
        for f in range(5):
            k = sched[t, f]
            if k < 0:
                continue
            o, a = axes[parts[k]][0][t], axes[parts[k]][1][t]
            rel = htips[t, f] - o
            s = rel @ a
            radial = rel - s * a
            radial /= max(np.linalg.norm(radial), 1e-6)
            ctarg.append((f, o + s * a + radial * (radius - depth)))
        stick_now = [(axes[p][0][t], axes[p][1][t]) for p in parts]

        def resid(x):
            kin.set(x[:3], x[3:6], x[6:])
            d = kin.d
            kp = d.xpos[kin.kp_bodies]
            rr = [((kp - target[t]) * weights[:, None]).ravel()]
            for f, pt in ctarg:
                b = tip_bodies[f]
                pw = d.xpos[b] + d.xmat[b].reshape(3, 3) @ pads[f]
                rr.append(w_contact * (pw - pt))
            cl = []
            for b in clear_bodies:
                p = d.xpos[b]
                for o, a in stick_now:
                    rel = p - o
                    s = rel @ a
                    if -0.07 < s < 0.085:
                        dist = np.linalg.norm(rel - s * a)
                        cl.append(w_clear * max(0.0, clear - dist))
                    else:
                        cl.append(0.0)
            rr.append(np.array(cl))
            dR = (R.from_rotvec(x[3:6]) * R.from_matrix(Rw[t]).inv()).as_rotvec()
            rr.append(0.02 * dR)
            if x_prev is not None:
                rr.append(0.03 * (x[6:] - x_prev[6:]))
                rr.append(0.03 * (x[3:6] - x_prev[3:6]))
                rr.append(0.3 * (x[:3] - x_prev[:3]))
            else:
                rr.append(0.002 * x[6:])
            return np.concatenate(rr)

        sol = least_squares(resid, x0, bounds=(lo, hi), method="trf", x_scale="jac",
                            max_nfev=300 if t == 0 else 60, diff_step=1e-6)
        x = sol.x
        x_prev = x
        out_pos[t], out_rv[t], out_q[t] = x[:3], x[3:6], x[6:]
        if verbose and t % 30 == 0:
            kp = kin.keypoints(x[:3], x[3:6], x[6:])
            e = np.linalg.norm(kp - target[t], axis=1)
            print(side, t, f"kp {e.mean():.4f} tip {e[TIP_IDX].mean():.4f} contacts {[(f, parts[sched[t,f]][-1]) for f in range(5) if sched[t,f]>=0]}", flush=True)
    quat = R.from_rotvec(out_rv).as_quat()[:, [3, 0, 1, 2]]
    for t in range(1, T):
        if np.dot(quat[t], quat[t - 1]) < 0:
            quat[t] = -quat[t]
    return {"pos": out_pos, "quat": quat, "q": out_q, "joints": kin.fingers, "sched": sched}


# ---------------------------------------------------------------------------------------------------------------
# Collision-aware contact retargeting: the sticks are capsules fitted to their collision hulls; hand collision hull
# vertices must stay outside them (no deep penetration), scheduled fingertips must touch them.

STICK_SEGMENT = (-0.074, 0.071)  # body-frame z extent of each stick's collision hulls
STICK_RADIUS = 0.0083


class HandCollider:
    def __init__(self, model, side, max_verts=80):
        self.m = model
        self.geoms, self.verts, self.finger_of = [], [], []
        for g in range(model.ngeom):
            b = model.geom_bodyid[g]
            name = model.body(b).name
            if not model.geom_contype[g] or not name.startswith(side + "_") or model.geom_type[g] != 7:
                continue
            mid = model.geom_dataid[g]
            v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
            v = R.from_quat(model.geom_quat[g][[1, 2, 3, 0]]).apply(v) + model.geom_pos[g]
            if len(v) > max_verts:  # farthest point subsampling keeps the hull shape
                idx = [0]
                dmin = np.linalg.norm(v - v[0], axis=1)
                for _ in range(max_verts - 1):
                    i = int(np.argmax(dmin)); idx.append(i)
                    dmin = np.minimum(dmin, np.linalg.norm(v - v[i], axis=1))
                v = v[idx]
            self.geoms.append(b); self.verts.append(v)
            f = next((k for k, fn in enumerate(FINGERS) if name.startswith(f"{side}_{fn}_")), -1)
            self.finger_of.append(f)
        self.counts = np.array([len(v) for v in self.verts])
        self.split = np.cumsum(self.counts)[:-1]
        self.local = np.concatenate(self.verts)
        self.body_idx = np.repeat(np.array(self.geoms), self.counts)
        self.finger_idx = np.array(self.finger_of)
        names = [model.body(b).name for b in self.geoms]
        # distal geoms (DP / elastomer) of each finger, the ones that should carry the contact
        self.tip_geom = {f: [i for i, n in enumerate(names) if n.startswith(f"{side}_{fn}_") and
                             (n.endswith("_DP") or n.endswith("elastomer"))] for f, fn in enumerate(FINGERS)}

    def world(self, d):
        xm = d.xmat[self.body_idx].reshape(-1, 3, 3)
        return np.einsum("nij,nj->ni", xm, self.local) + d.xpos[self.body_idx]

    def geom_distances(self, d, o, a):
        """Per hand geom: min over its hull vertices of (distance to the stick segment - radius)."""
        p = self.world(d) - o
        s = np.clip(p @ a, *STICK_SEGMENT)
        dist = np.linalg.norm(p - s[:, None] * a, axis=1) - STICK_RADIUS
        return np.minimum.reduceat(dist, np.concatenate([[0], self.split]))


def stick_frames(demo):
    out = {}
    for p in demo.part_order:
        pos, q = demo.part_pose(p)
        out[p] = (np.asarray(pos), R.from_quat(np.asarray(q)[:, [1, 2, 3, 0]]).apply([0, 0, 1]))
    return out


def retarget_hand_collision(model, semantics, demo, side, sched, init, touch=-0.0004, clearance=0.001,
                            w_pen=30.0, w_touch=15.0, w_kp=1.0, w_anchor=0.0, verbose=False):
    kin = HandKinematics(model, side, semantics)
    col = HullCollider(model, side)
    frames = stick_frames(demo)
    parts = list(frames)
    target = human_keypoints(demo, side)
    T, nf = len(target), len(kin.fingers)
    weights = np.ones(21) * w_kp
    weights[0] = 2.0
    lo = np.concatenate([-np.inf * np.ones(6), kin.lo]); hi = np.concatenate([np.inf * np.ones(6), kin.hi])
    out = np.zeros((T, 6 + nf))
    x_prev = None
    anchors = contact_anchors(demo, side, sched) if w_anchor > 0 else None
    tip_bodies = [model.body(f"{side}_{f}_fingertip").id for f in FINGERS]
    pads = np.array([PAD_POINTS[f] for f in FINGERS])
    tip_mask = np.zeros(len(col.geoms), bool)
    for f in range(5):
        tip_mask[col.tip_geom[f]] = True
    for t in range(T):
        x0 = np.concatenate([init["pos"][t], R.from_quat(init["quat"][t][[1, 2, 3, 0]]).as_rotvec(), init["q"][t]]) \
            if x_prev is None else x_prev.copy()
        x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
        sticks = [(frames[p][0][t], frames[p][1][t]) for p in parts]
        touching = [(f, sched[t, f]) for f in range(5) if sched[t, f] >= 0]
        allowed = np.zeros((len(parts), len(col.geoms)), bool)  # geoms allowed to touch (no penetration term softening)
        for f, k in touching:
            allowed[k, col.tip_geom[f]] = True

        def resid(x):
            kin.set(x[:3], x[3:6], x[6:])
            d = kin.d
            kp = d.xpos[kin.kp_bodies]
            rr = [((kp - target[t]) * weights[:, None]).ravel()]
            for k, (o, a) in enumerate(sticks):
                dist = col.geom_distances(d, o, a)
                limit = np.where(allowed[k], touch - 0.0006, clearance)
                rr.append(w_pen * np.maximum(0.0, limit - dist))
                for f, kk in touching:
                    if kk == k:
                        rr.append([w_touch * (dist[col.tip_geom[f]].min() - touch)])
            if anchors is not None:
                for f, kk in touching:
                    b = tip_bodies[f]
                    pw = d.xpos[b] + d.xmat[b].reshape(3, 3) @ pads[f]
                    rr.append(w_anchor * (pw - anchors[t, f]))
            if x_prev is not None:
                rr.append(0.03 * (x[6:] - x_prev[6:]))
                rr.append(0.05 * (x[3:6] - x_prev[3:6]))
                rr.append(0.3 * (x[:3] - x_prev[:3]))
            return np.concatenate([np.atleast_1d(np.asarray(r, float)) for r in rr])

        sol = least_squares(resid, x0, bounds=(lo, hi), method="trf", x_scale="jac",
                            max_nfev=400 if t == 0 else 80, diff_step=1e-6)
        if t == 0:  # first frame: also try from opened fingers, keep the lower cost (escapes penetrating starts)
            for scale in (0.5, 0.0):
                xs = x0.copy(); xs[6:] = np.clip(x0[6:] * scale, kin.lo, kin.hi)
                alt = least_squares(resid, xs, bounds=(lo, hi), method="trf", x_scale="jac", max_nfev=600,
                                    diff_step=1e-6)
                if alt.cost < sol.cost:
                    sol = alt
        x_prev = sol.x
        out[t] = sol.x
        if verbose and t % 30 == 0:
            kin.set(sol.x[:3], sol.x[3:6], sol.x[6:])
            e = np.linalg.norm(kin.d.xpos[kin.kp_bodies] - target[t], axis=1)
            ds = [col.geom_distances(kin.d, o, a) for o, a in sticks]
            print(side, t, f"kp {e.mean():.4f} tip {e[TIP_IDX].mean():.4f} minpen {min(x.min() for x in ds)*1000:.1f}mm",
                  "touch", [(f, k, round(ds[k][col.tip_geom[f]].min() * 1000, 1)) for f, k in touching], flush=True)
    quat = R.from_rotvec(out[:, 3:6]).as_quat()[:, [3, 0, 1, 2]]
    for t in range(1, T):
        if np.dot(quat[t], quat[t - 1]) < 0:
            quat[t] = -quat[t]
    return {"pos": out[:, :3], "quat": quat, "q": out[:, 6:], "joints": kin.fingers, "sched": sched}


def contact_anchors(demo, side, sched, depth=0.0015):
    """Per frame and finger: world target of the fingertip pad, from a contact point fixed in the stick frame.

    For each contiguous segment in which a finger touches one stick, the human pad position projected onto the
    stick surface is averaged in the stick's own frame; the anchor follows the reference stick pose rigidly.
    """
    pads = human_pads(demo, side)
    parts = list(demo.part_order)
    poses = {p: demo.part_pose(p) for p in parts}
    T = len(pads)
    anchors = np.full((T, 5, 3), np.nan)
    for f in range(5):
        t = 0
        while t < T:
            k = sched[t, f]
            u = t
            while u < T and sched[u, f] == k:
                u += 1
            if k >= 0:
                pos, q = poses[parts[k]]
                Rk = R.from_quat(np.asarray(q)[t:u][:, [1, 2, 3, 0]])
                local = Rk.inv().apply(pads[t:u, f] - np.asarray(pos)[t:u])
                s = np.clip(local[:, 2], STICK_SEGMENT[0] + 0.01, STICK_SEGMENT[1] - 0.01)
                radial = local[:, :2] / np.maximum(np.linalg.norm(local[:, :2], axis=1, keepdims=True), 1e-6)
                mean_dir = radial.mean(0); mean_dir /= max(np.linalg.norm(mean_dir), 1e-6)
                pt = np.array([*(mean_dir * (STICK_RADIUS - depth)), s.mean()])
                anchors[t:u, f] = Rk.apply(np.repeat(pt[None], u - t, 0)) + np.asarray(pos)[t:u]
            t = u
    return anchors


class HullCollider(HandCollider):
    """Exact penetration test of the stick capsule against each hand collision hull (convex, face planes)."""

    def __init__(self, model, side, n_axis=40, hull_verts=120):
        from scipy.spatial import ConvexHull
        super().__init__(model, side, max_verts=10 ** 6)
        self.gids, self.planes = [], []
        for g in range(model.ngeom):
            name = model.body(model.geom_bodyid[g]).name
            if not model.geom_contype[g] or not name.startswith(side + "_") or model.geom_type[g] != 7:
                continue
            mid = model.geom_dataid[g]
            v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
            if len(v) > hull_verts:  # farthest point subsample, then its hull (slightly inside the full hull)
                idx = [0]
                dmin = np.linalg.norm(v - v[0], axis=1)
                for _ in range(hull_verts - 1):
                    i = int(np.argmax(dmin)); idx.append(i)
                    dmin = np.minimum(dmin, np.linalg.norm(v - v[i], axis=1))
                v = v[idx]
            self.gids.append(g); self.planes.append(ConvexHull(v).equations)  # n.x + d <= 0 inside (mesh frame)
        self.np_ = np.array([len(p) for p in self.planes])
        self.P = np.concatenate(self.planes)          # (sumF, 4)
        self.owner = np.repeat(np.arange(len(self.gids)), self.np_)
        self.axis_s = np.linspace(*STICK_SEGMENT, n_axis)

    def geom_distances(self, d, o, a):
        pts = o + self.axis_s[:, None] * a              # (S, 3) world
        gx = d.geom_xpos[self.gids]; gm = d.geom_xmat[self.gids].reshape(-1, 3, 3)
        local = np.einsum("gji,gsj->gsi", gm, pts[None] - gx[:, None])   # (G, S, 3) in geom frame
        lp = local[self.owner]                           # (sumF, S, 3)
        sd = np.einsum("fsi,fi->fs", lp, self.P[:, :3]) + self.P[:, 3:4]  # (sumF, S)
        # per geom: max over its planes (signed distance lower bound), then min over axis samples
        starts = np.concatenate([[0], np.cumsum(self.np_)[:-1]])
        per = np.maximum.reduceat(sd, starts, axis=0)    # (G, S)
        return per.min(1) - STICK_RADIUS
