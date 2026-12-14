"""Keypoint IK retargeting: MANO-21 human hand keypoints -> Sharpa Wave wrist pose + finger joints.

For every 30 Hz reference frame and every participating hand, a damped least-squares (Levenberg-Marquardt)
solve over the free wrist (6 DoF) and the 22 finger joints minimises the weighted distance between the robot
hand keypoints (wrist frame origin + 20 finger body origins, the benchmark correspondence) and the human
reference keypoints. Frames are warm-started from the previous solution, so the plan is temporally smooth.
"""

import numpy as np
import mujoco

# MANO stores wrist, then index, middle, pinky, ring, thumb joints, followed by five fingertips.
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
# Fingertip pad points (benchmark correspondence), in the fingertip body frame.
PAD_OFFSET = {"thumb": [0.001396, 0.0, 0.000319], "index": [0.003567, 0.0, -0.001245],
              "middle": [0.003567, 0.0, -0.001245], "ring": [0.003567, 0.0, -0.001245],
              "pinky": [0.003567, 0.0, -0.001245]}
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
KEYPOINT_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}


def human_keypoints(demo, side):
    """(T, 21, 3) human keypoints in the benchmark order: wrist, then thumb..pinky base-to-tip."""
    return np.asarray(demo.hands[side].joints_m)[:, MANO_KEYPOINT_INDICES]


class HandIK:
    def __init__(self, model, side):
        self.m = model
        self.d = mujoco.MjData(model)
        self.side = side
        self.wrist_body = model.body(f"{side}_hand_C_MC").id
        self.bodies = [self.wrist_body] + [model.body(f"{side}_{b}").id for f in FINGERS for b in KEYPOINT_BODIES[f]]
        j = model.joint(f"{side}_wrist_joint")
        self.free_q, self.free_v = j.qposadr[0], j.dofadr[0]
        names = [model.joint(i).name for i in range(model.njnt)]
        self.finger_joints = [i for i, n in enumerate(names) if n.startswith(side + "_") and n != f"{side}_wrist_joint"]
        self.finger_names = [names[i] for i in self.finger_joints]
        self.fq = np.array([model.jnt_qposadr[i] for i in self.finger_joints])
        self.fv = np.array([model.jnt_dofadr[i] for i in self.finger_joints])
        self.lo = model.jnt_range[self.finger_joints, 0]
        self.hi = model.jnt_range[self.finger_joints, 1]
        self.vcols = np.concatenate([np.arange(self.free_v, self.free_v + 6), self.fv])
        w = np.ones(21)
        w[0] = 2.0
        w[[4, 8, 12, 16, 20]] = 2.0
        self.w = w
        finger_of = {}
        for f in FINGERS:
            for b in range(model.nbody):
                if model.body(b).name.startswith(f"{side}_{f}_"):
                    finger_of[b] = FINGERS.index(f)
        palm = model.body(f"{side}_hand_C_MC").id
        self.hand_geoms = [(g, finger_of.get(model.geom_bodyid[g], 5)) for g in range(model.ngeom)
                           if (model.geom_bodyid[g] in finger_of or model.geom_bodyid[g] == palm)
                           and model.geom_contype[g] + model.geom_conaffinity[g] > 0]
        self.tip_bodies = [model.body(f"{side}_{f}_fingertip").id for f in FINGERS]
        self.tip_off = [np.array(PAD_OFFSET[f]) for f in FINGERS]

    def set(self, pos, quat, fq):
        self.d.qpos[self.free_q:self.free_q + 3] = pos
        self.d.qpos[self.free_q + 3:self.free_q + 7] = quat
        self.d.qpos[self.fq] = fq
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)

    def points(self):
        return self.d.xpos[self.bodies].copy()

    def clearance_rows(self, c, jp):
        """One-sided rows keeping hand geoms at least margin (per finger) away from object geoms."""
        m, d = self.m, self.d
        rows, res = [], []
        fromto = np.zeros(6)
        jr = np.zeros((3, m.nv))
        for g, finger in self.hand_geoms:
            margin = c["margin"][finger]
            if margin <= 0:
                continue
            pg = d.geom_xpos[g]
            for o in c["geoms"]:
                if np.linalg.norm(pg - d.geom_xpos[o]) > m.geom_rbound[g] + m.geom_rbound[o] + margin:
                    continue
                dist = mujoco.mj_geomDistance(m, d, g, o, margin, fromto)
                if dist >= margin:
                    continue
                a, b = fromto[:3].copy(), fromto[3:].copy()
                n = a - b
                nn = np.linalg.norm(n)
                if nn < 1e-9:
                    continue
                n = n / nn if dist >= 0 else -n / nn
                mujoco.mj_jac(m, d, jp, jr, a, m.geom_bodyid[g])
                rows.append(c["gain"] * (n @ jp[:, self.vcols]))
                res.append(c["gain"] * (margin - dist))
        return rows, res

    def pads(self):
        return np.array([self.d.xpos[b] + self.d.xmat[b].reshape(3, 3) @ o for b, o in zip(self.tip_bodies, self.tip_off)])

    def solve(self, target, pos, quat, fq, iters=60, lam=1e-3, reg=None, q_ref=None, contact=None, clearance=None):
        pos, quat, fq = np.array(pos, float), np.array(quat, float), np.array(fq, float)
        jp = np.zeros((3, self.m.nv))
        for _ in range(iters):
            self.set(pos, quat, fq)
            p = self.points()
            err = (target - p) * self.w[:, None]
            J = np.zeros((63, len(self.vcols)))
            for k, b in enumerate(self.bodies):
                mujoco.mj_jacBody(self.m, self.d, jp, None, b)
                J[3 * k:3 * k + 3] = jp[:, self.vcols] * self.w[k]
            e = err.reshape(-1)
            if contact is not None:
                # contact rows: n . (pad - surface) = -depth, for each active finger (weight per finger)
                surf, weights, depth = contact["surface"], contact["weights"], contact["depth"]
                pads = self.pads()
                rows, res = [], []
                jr = np.zeros((3, self.m.nv))
                for k in np.flatnonzero(weights > 0):
                    v, n = surf(pads[k])
                    mujoco.mj_jac(self.m, self.d, jp, jr, pads[k], self.tip_bodies[k])
                    sd = float(n @ (pads[k] - v))
                    wk = weights[k] * contact["gain"]
                    rows.append(wk * (n @ jp[:, self.vcols]))
                    res.append(wk * (-depth[k] - sd))
                if rows:
                    J = np.vstack([J, np.array(rows)])
                    e = np.concatenate([e, np.array(res)])
            if clearance is not None:
                rows, res = self.clearance_rows(clearance, jp)
                if rows:
                    J = np.vstack([J, np.array(rows)])
                    e = np.concatenate([e, np.array(res)])
            A = J.T @ J + lam * np.eye(J.shape[1])
            g = J.T @ e
            if reg is not None and q_ref is not None:
                A[6:, 6:] += reg * np.eye(len(fq))
                g[6:] += reg * (q_ref - fq)
            dx = np.linalg.solve(A, g)
            # free joint: linear velocity in world, angular velocity in body frame (MuJoCo convention)
            pos = pos + dx[:3]
            dq = np.zeros(4)
            mujoco.mju_mulQuat(dq, quat, np.r_[1.0, 0.5 * dx[3:6]])
            quat = dq / np.linalg.norm(dq)
            fq = np.clip(fq + dx[6:], self.lo, self.hi)
            if np.linalg.norm(dx) < 1e-6:
                break
        self.set(pos, quat, fq)
        return pos, quat, fq, self.points()


def initial_wrist_guess(demo, side, frame, axes):
    """Wrist pose from the MANO wrist (position + rotation), mapped through the benchmark axis alignment."""
    from scipy.spatial.transform import Rotation
    h = demo.hands[side]
    R_mano = Rotation.from_quat(np.asarray(h.mano_quat)[frame, 0], scalar_first=True).as_matrix()
    R_wrist = R_mano @ np.asarray(axes).T
    q = Rotation.from_matrix(R_wrist).as_quat(scalar_first=True)
    return np.asarray(h.joints_m)[frame, 0], q


class ObjectSurface:
    """Object surface as a dense vertex cloud with normals (KD-tree), posed per frame."""

    def __init__(self, vertices, normals):
        from scipy.spatial import cKDTree
        self.v, self.n = np.asarray(vertices, float), np.asarray(normals, float)
        self.tree = cKDTree(self.v)
        self.pos, self.R = np.zeros(3), np.eye(3)

    def set_pose(self, pos, quat_wxyz):
        from scipy.spatial.transform import Rotation
        self.pos, self.R = np.asarray(pos, float), Rotation.from_quat(quat_wxyz, scalar_first=True).as_matrix()

    def signed_distance(self, world_points):
        local = (np.atleast_2d(world_points) - self.pos) @ self.R
        _, i = self.tree.query(local)
        return np.einsum("ij,ij->i", local - self.v[i], self.n[i])

    def __call__(self, world_point):
        """Nearest surface vertex and its outward normal, in world coordinates."""
        local = (world_point - self.pos) @ self.R
        _, i = self.tree.query(local)
        return self.R @ self.v[i] + self.pos, self.R @ self.n[i]


# MANO vertices at the fingertip pads (benchmark correspondence), thumb..pinky.
MANO_TIP_VERTICES = (766, 327, 442, 578, 694)


def contact_schedule(demo, side, surface, part, on_m=0.025, full_m=0.012, smooth=5):
    """Per frame and finger, a contact weight in [0, 1] from the human pad's distance to the object."""
    pos, quat = demo.part_pose(part)
    verts = np.asarray(demo.hands[side].vertices_m)
    T = len(verts)
    dist = np.zeros((T, 5))
    for t in range(T):
        surface.set_pose(pos[t], quat[t])
        dist[t] = surface.signed_distance(verts[t][list(MANO_TIP_VERTICES)])
    w = np.clip((on_m - dist) / (on_m - full_m), 0.0, 1.0)
    if smooth > 1:  # temporal smoothing so contacts ramp in and out
        k = np.ones(smooth) / smooth
        w = np.stack([np.convolve(np.pad(w[:, f], smooth // 2, mode="edge"), k, mode="valid") for f in range(5)], 1)
    return w, dist


def retarget(model, demo, side, axes, contact=None):
    """contact: None or dict(part, surface (ObjectSurface), depth (m, scalar or per finger), gain, fingers mask)."""
    ik = HandIK(model, side)
    tgt = human_keypoints(demo, side)
    T = len(tgt)
    pos, quat = initial_wrist_guess(demo, side, 0, axes)
    fq = np.clip(np.zeros(len(ik.fq)), ik.lo, ik.hi)
    sched = None
    if contact is not None:
        sched, _ = contact_schedule(demo, side, contact["surface"], contact["part"],
                                    contact.get("on_m", 0.025), contact.get("full_m", 0.012))
        sched = sched * np.asarray(contact.get("fingers", np.ones(5)))[None]
        opos, oquat = demo.part_pose(contact["part"])
    P, Q, F, E, W = [], [], [], [], []
    for t in range(T):
        if t == 0:
            pos, quat, fq, _ = ik.solve(tgt[t], pos, quat, fq, iters=300)
        prev = fq.copy()
        c = None
        if sched is not None and sched[t].max() > 0:
            contact["surface"].set_pose(opos[t], oquat[t])
            c = dict(surface=contact["surface"], weights=sched[t],
                     depth=np.broadcast_to(np.asarray(contact["depth"], float), (5,)) * sched[t],
                     gain=contact.get("gain", 3.0))
        cl = None
        if contact is not None and contact.get("margin", 0) > 0:
            mg = contact["margin"] * (1.0 - (sched[t] if sched is not None else np.zeros(5)))
            cl = dict(geoms=contact["geoms"], gain=contact.get("clear_gain", 10.0),
                      margin=np.r_[mg, contact["margin"] * (1.0 - sched[t].max())])
            obj = model.joint(contact["joint"])
            ik.d.qpos[obj.qposadr[0]:obj.qposadr[0] + 3] = opos[t]
            ik.d.qpos[obj.qposadr[0] + 3:obj.qposadr[0] + 7] = oquat[t]
        pos, quat, fq, pts = ik.solve(tgt[t], pos, quat, fq, iters=80, reg=1e-3, q_ref=prev, contact=c,
                                      clearance=cl)
        P.append(pos); Q.append(quat); F.append(fq); E.append(np.linalg.norm(pts - tgt[t], axis=1))
        W.append(sched[t] if sched is not None else np.zeros(5))
    return dict(pos=np.array(P), quat=np.array(Q), fq=np.array(F), err=np.array(E), contact=np.array(W),
                names=ik.finger_names)


def smooth_plan(plan, sides, sigma_frames):
    """Gaussian temporal smoothing of wrist position, wrist quaternion (sign-aligned) and finger joints."""
    if sigma_frames <= 0:
        return plan
    from scipy.ndimage import gaussian_filter1d
    out = dict(plan)
    for s in sides:
        out[f"{s}_pos"] = gaussian_filter1d(plan[f"{s}_pos"], sigma_frames, axis=0, mode="nearest")
        out[f"{s}_fq"] = gaussian_filter1d(plan[f"{s}_fq"], sigma_frames, axis=0, mode="nearest")
        q = np.array(plan[f"{s}_quat"], float)
        for i in range(1, len(q)):
            if np.dot(q[i], q[i - 1]) < 0:
                q[i] = -q[i]
        q = gaussian_filter1d(q, sigma_frames, axis=0, mode="nearest")
        out[f"{s}_quat"] = q / np.linalg.norm(q, axis=1, keepdims=True)
    return out
