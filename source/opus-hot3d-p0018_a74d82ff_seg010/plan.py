"""Offline plan: IK retarget + contact-aware grasp tightening + pose-servo feedforward, sampled at any time.

* retarget.retarget gives the kinematic wrist pose and finger joints per 30 Hz frame.
* Per finger, a contact signal is derived from the human demo (MANO finger vertices close to the object
  surface); fingers in contact get an extra flexion offset so the position servos squeeze the object.
* The free-wrist pose servo is a spring-damper against absolute velocity on a ~3.2 kg carriage, so wrist
  targets get feedforward: x_cmd = x + (kd/kp) v + (M/kp) a ; rotation analogous in the body frame.
"""

import numpy as np
import mujoco
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from retarget import retarget, MANO_KEYPOINT_INDICES, FINGER_ORDER

DEFAULTS = dict(
    contact_dist_m=0.012,     # human finger vertex to object surface distance counted as contact
    flex_offset_rad=0.1,      # extra flexion added to contacting fingers
    contact_depth_m=0.008,    # fingertip pad targets are placed this far inside the object surface
    contact_weight=4.0,       # IK weight of the pad contact targets (keypoint weight 1, tips 2)
    contact_ik_dist_m=0.015,
    section_radius_m=0.02,
    table_pinch=True,         # horizontal pinch while the object is near its resting height
    table_pinch_height_m=0.04,
    pinch_half_width_m=0.010,
    pinch_preshape=True,
    pinch_sticky=True,
    pinch_com_shift_m=0.0,
    pinch_thumb_mid=False,
    pinch_spread_m=0.0,
    pinch_middle_weight=1.0,
    pinch_close_frames=6,
    pinch_open_m=0.012,
    pad_orient_weight=0.0,
    pad_orient_len_m=0.012,    # neighbourhood used to estimate the local cross-section centre  # human fingertip-surface distance used for the contact targets
    contact_dilate_frames=4,  # close a little earlier / open a little later
    contact_smooth_frames=2.0,
    smooth_sigma_frames=1.0,  # smoothing of the kinematic plan before differentiation
    ff_vel=1.0, ff_acc=1.0,   # feedforward scales
    hold_mass_kg=0.15,
)

# finger joints (suffixes) that receive the flexion offset, with a per-joint scale
FLEX_JOINTS = {
    "thumb": {"thumb_CMC_FE": 0.5, "thumb_MCP_FE": 1.0, "thumb_IP": 1.0},
    "index": {"index_MCP_FE": 1.0, "index_PIP": 1.0, "index_DIP": 1.0},
    "middle": {"middle_MCP_FE": 1.0, "middle_PIP": 1.0, "middle_DIP": 1.0},
    "ring": {"ring_MCP_FE": 1.0, "ring_PIP": 1.0, "ring_DIP": 1.0},
    "pinky": {"pinky_MCP_FE": 1.0, "pinky_PIP": 1.0, "pinky_DIP": 1.0},
}
# MANO-21 (bench order) keypoint index ranges per finger: 1-4 thumb, 5-8 index, ...
FINGER_KP = {f: list(range(1 + 4 * i, 5 + 4 * i)) for i, f in enumerate(FINGER_ORDER)}


def object_surface_world(model, demo, part):
    """Object visual-mesh vertices in world frame per demo frame (T, N, 3)."""
    body = model.body(demo.objects[part].root_body if part in demo.objects else "object_" + part).id
    verts = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == body and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH \
                and model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
            mid = model.geom_dataid[g]
            v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
            r = Rotation.from_quat(model.geom_quat[g], scalar_first=True)
            verts.append(r.apply(v) + model.geom_pos[g])
    local = np.concatenate(verts)
    if len(local) > 6000:
        local = local[np.linspace(0, len(local) - 1, 6000).astype(int)]
    pos, wxyz = demo.part_pose(part)
    return np.stack([Rotation.from_quat(wxyz[t], scalar_first=True).apply(local) + pos[t] for t in range(len(pos))])


def finger_contacts(demo, side, surface, dist):
    """(T, 5) binary contact per finger from MANO vertices assigned to their nearest finger keypoint."""
    hand = demo.hands[side]
    kp = hand.joints_m[:, MANO_KEYPOINT_INDICES]
    T = len(kp)
    # assign vertices to fingers at frame 0 (nearest keypoint); wrist/palm vertices excluded
    _, idx = cKDTree(kp[0]).query(hand.vertices_m[0])
    out = np.zeros((T, 5))
    for t in range(T):
        d, _ = cKDTree(surface[t]).query(hand.vertices_m[t])
        for i, f in enumerate(FINGER_ORDER):
            sel = np.isin(idx, FINGER_KP[f][1:])  # distal part of the finger
            out[t, i] = float(sel.any() and d[sel].min() < dist)
    return out


MANO_TIP_VERTICES = {"thumb": 766, "index": 327, "middle": 442, "ring": 578, "pinky": 694}
PAD_POINTS = {"thumb": [0.001396, 0.0, 0.000319]}
PAD_DEFAULT = [0.003567, 0.0, -0.001245]


def object_mesh_local(model, body_name):
    import trimesh
    body = model.body(body_name).id
    V, F, off = [], [], 0
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == body and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH \
                and model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
            mid = model.geom_dataid[g]
            v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
            f = model.mesh_face[model.mesh_faceadr[mid]:model.mesh_faceadr[mid] + model.mesh_facenum[mid]]
            V.append(Rotation.from_quat(model.geom_quat[g], scalar_first=True).apply(v) + model.geom_pos[g])
            F.append(f + off); off += len(v)
    return trimesh.Trimesh(np.concatenate(V), np.concatenate(F), process=False)


class ContactTargets:
    """IK targets that put each contacting robot fingertip pad slightly inside the object where the human touches."""

    def __init__(self, model, demo, part, sides, p):
        import trimesh
        self.mesh = object_mesh_local(model, demo.objects[part].root_body)
        self.com = np.array(model.body(demo.objects[part].root_body).ipos)
        rng = np.random.default_rng(0)
        tri = self.mesh.triangles
        area = self.mesh.area_faces
        idx = rng.choice(len(tri), size=60000, p=area / area.sum())
        u, v = rng.random((2, len(idx)))
        su = np.sqrt(u)
        self.samples = (1 - su)[:, None] * tri[idx, 0] + (su * (1 - v))[:, None] * tri[idx, 1] + (su * v)[:, None] * tri[idx, 2]
        self.normals = self.mesh.face_normals[idx]
        self.tree = cKDTree(self.samples)
        self.pos, self.wxyz = demo.part_pose(part)
        self.p = p
        self.targets = {}
        self.inward = {}
        V = np.asarray(self.mesh.vertices)
        self.zmin = np.array([(Rotation.from_quat(self.wxyz[t], scalar_first=True).apply(V) + self.pos[t])[:, 2].min()
                              for t in range(len(self.pos))])
        for side in sides:
            verts = demo.hands[side].vertices_m
            T = len(verts)
            tg = np.full((T, 5, 3), np.nan); dist = np.full((T, 5), np.inf)
            ind = np.zeros((T, 5, 3)); alphas = np.zeros(T)
            # pinch blend: raw from object height; optionally sticky over the hand's contact episode
            near = np.zeros(T, bool)
            for t in range(T):
                R = Rotation.from_quat(self.wxyz[t], scalar_first=True)
                tips = np.array([verts[t, MANO_TIP_VERTICES[f]] for f in FINGER_ORDER])
                near[t] = self.tree.query(R.inv().apply(tips - self.pos[t]))[0].min() < 0.03
            araw = np.clip(1.0 - (self.zmin - self.zmin[0]) / p["table_pinch_height_m"], 0.0, 1.0)
            alpha_s = araw * near
            if p["pinch_sticky"]:
                for t in range(1, T):
                    if near[t]:
                        alpha_s[t] = max(alpha_s[t], alpha_s[t - 1])
                alpha_s = gaussian_filter1d(alpha_s, 2.0)
            for t in range(T):
                R = Rotation.from_quat(self.wxyz[t], scalar_first=True)
                tips = np.array([verts[t, MANO_TIP_VERTICES[f]] for f in FINGER_ORDER])
                local = R.inv().apply(tips - self.pos[t])
                dd, k = self.tree.query(local)
                closest, n = self.samples[k], self.normals[k]
                inside = np.einsum("ij,ij->i", local - closest, n) < 0
                dist[t] = np.where(inside, -dd, dd)
                # direction towards the local cross-section centre of the object (robust inward direction)
                inward = np.zeros((5, 3))
                for i in range(5):
                    nb = self.tree.query_ball_point(closest[i], p["section_radius_m"])
                    c = self.samples[nb].mean(0)
                    v = c - closest[i]
                    inward[i] = v / np.linalg.norm(v) if np.linalg.norm(v) > 1e-4 else -n[i]
                tg[t] = R.apply(closest + p["contact_depth_m"] * inward) + self.pos[t]
                ind[t] = R.apply(inward)
                # near the table, fingers cannot wrap under the handle: horizontal pinch across it instead
                alpha = alpha_s[t]
                alphas[t] = alpha
                if alpha > 0 and p["table_pinch"]:
                    k0 = self.tree.query(local[1])[1]  # section around the index contact
                    nb = self.tree.query_ball_point(self.samples[k0], p["section_radius_m"])
                    pts = self.samples[nb]; c = pts.mean(0)
                    axis = np.linalg.svd(pts - c, full_matrices=False)[2][0]
                    cw, aw = R.apply(c) + self.pos[t], R.apply(axis)
                    h = np.cross(aw, [0, 0, 1.0]); h /= np.linalg.norm(h)
                    sgn = np.sign(np.dot(tips[0] - tips[1], h)) or 1.0
                    ramp = np.clip(t / p["pinch_close_frames"], 0, 1) if p["pinch_preshape"] else 1.0
                    off = p["pinch_half_width_m"] - p["contact_depth_m"] * ramp + (1 - ramp) * p["pinch_open_m"]
                    axial = np.array([np.dot(R.apply(self.samples[self.tree.query(local[i])[1]]) + self.pos[t] - cw, aw)
                                      for i in range(5)])
                    if p["pinch_thumb_mid"]:  # thumb opposite the middle of index..ring: 3-point grasp vs. torque
                        axial[0] = 0.5 * (axial[1] + axial[3])
                    if p["pinch_spread_m"] > 0:  # spread index / ring along the handle
                        mid = 0.5 * (axial[1] + axial[3]); sgn_ir = np.sign(axial[1] - axial[3]) or 1.0
                        axial[1] = mid + sgn_ir * max(abs(axial[1] - mid), p["pinch_spread_m"])
                        axial[3] = mid - sgn_ir * max(abs(axial[3] - mid), p["pinch_spread_m"])
                    for i in range(5):
                        ci = cw + aw * axial[i]  # along-axis position of this finger's contact
                        if p["pinch_com_shift_m"] > 0:  # slide the pinch towards the object's centre of mass
                            com_w = R.apply(self.com) + self.pos[t]
                            ci = ci + aw * np.clip(np.dot(com_w - ci, aw), -p["pinch_com_shift_m"], p["pinch_com_shift_m"])
                        side_dir = (sgn if i == 0 else -sgn) * h
                        tg[t, i] = alpha * (ci + side_dir * off) + (1 - alpha) * tg[t, i]
                        v = alpha * (-side_dir) + (1 - alpha) * ind[t, i]
                        ind[t, i] = v / max(np.linalg.norm(v), 1e-6)
            w = (dist < p["contact_ik_dist_m"]).astype(float)
            if p["table_pinch"] and p["pinch_preshape"]:
                for i in range(4):  # thumb, index, middle, ring engage in the table phase
                    w[:, i] = np.maximum(w[:, i], (alphas > 0.5) & (np.arange(T) < T // 2) & (dist.min(1) < 0.03))
            # opposition: fingers only squeeze while the thumb does, and the thumb only with some finger
            thumb = w[:, 0].copy()
            w[:, 1:] *= thumb[:, None]
            w[:, 0] *= w[:, 1:].max(1)
            w = gaussian_filter1d(w, 1.0, axis=0)
            w[:, 2] *= 1.0 - alphas * (1.0 - p["pinch_middle_weight"])
            self.inward[side] = ind
            self.targets[side] = (tg, w, dist)

    def __call__(self, ik, side, t):
        tg, w, _ = self.targets[side]
        out = []
        for i, f in enumerate(FINGER_ORDER):
            if w[t, i] > 0.05:
                b = ik.m.body(f"{side}_{f}_fingertip").id
                pad = np.array(PAD_POINTS.get(f, PAD_DEFAULT))
                out.append((b, pad, tg[t, i], self.p["contact_weight"] * w[t, i]))
                if self.p["pad_orient_weight"] > 0:  # pad normal (+x of the fingertip frame) faces the object
                    L = self.p["pad_orient_len_m"]
                    out.append((b, pad - np.array([L, 0, 0]), tg[t, i] - L * self.inward[side][t, i],
                                self.p["pad_orient_weight"] * w[t, i]))
        return out


def subtree_inertia(model, side):
    """Mass and inertia (about the carriage origin, carriage frame) of the wrist carriage subtree at zero pose."""
    d = mujoco.MjData(model)
    mujoco.mj_kinematics(model, d)
    root = model.body(f"{side}_wrist_carriage").id
    R0 = d.xmat[root].reshape(3, 3); p0 = d.xpos[root]
    M, I = 0.0, np.zeros((3, 3))
    for b in range(model.nbody):
        a = b
        while a and a != root:
            a = model.body_parentid[a]
        if a != root:
            continue
        m = model.body_mass[b]
        Rb = R0.T @ d.ximat[b].reshape(3, 3)
        c = R0.T @ (d.xipos[b] - p0)
        I += Rb @ np.diag(model.body_inertia[b]) @ Rb.T + m * (c @ c * np.eye(3) - np.outer(c, c))
        M += m
    return M, I


class Plan:
    def __init__(self, model, demo, sides, semantics, params=None):
        self.p = dict(DEFAULTS, **(params or {}))
        p = self.p
        self.sides = sides
        self.time = np.asarray(demo.time_s, float)
        part = demo.part_order[0]
        surface = object_surface_world(model, demo, part)
        self.contact_fn = ContactTargets(model, demo, part, sides, p)
        self.rt = retarget(model, demo, sides, contact_fn=self.contact_fn if p["contact_weight"] > 0 else None)
        self.splines = {}
        opos, owxyz = demo.part_pose(part)
        orot = Rotation.from_quat(owxyz, scalar_first=True)
        self.obj_rot0 = orot[0]
        self.obj_pos = CubicSpline(self.time, opos)
        rel = (orot[0].inv() * orot).as_rotvec()
        self.obj_rot = CubicSpline(self.time, rel)
        self.grip_spline = {}
        for side in sides:
            tg_, w_, d_ = self.contact_fn.targets[side]
            grip = np.minimum(w_[:, 0], w_[:, 1:].max(1))
            self.grip_spline[side] = CubicSpline(self.time, np.clip(grip * 1.5, 0, 1))
        for side in sides:
            r = self.rt[side]
            names = r["names"]
            q = r["q"].copy()
            c = finger_contacts(demo, side, surface, p["contact_dist_m"])
            c = maximum_filter1d(c, size=2 * p["contact_dilate_frames"] + 1, axis=0)
            c = gaussian_filter1d(c, p["contact_smooth_frames"], axis=0) if p["contact_smooth_frames"] > 0 else c
            r["contact"] = c
            for i, f in enumerate(FINGER_ORDER):
                for suffix, scale in FLEX_JOINTS[f].items():
                    j = names.index(f"{side}_{suffix}")
                    q[:, j] += p["flex_offset_rad"] * scale * c[:, i]
            lo = np.array([model.joint(n).range[0] for n in names]); hi = np.array([model.joint(n).range[1] for n in names])
            q = np.clip(q, lo, hi)
            pos = gaussian_filter1d(r["pos"], p["smooth_sigma_frames"], axis=0, mode="nearest")
            rot = Rotation.from_quat(r["wxyz"], scalar_first=True)
            # smooth rotation via rotvec relative to a running reference
            rv = np.zeros((len(rot), 3)); ref = rot[0]
            rel = (ref.inv() * rot).as_rotvec()
            # unwrap not needed for moderate rotations relative to frame 0; guard with continuity
            for t in range(1, len(rel)):
                if np.linalg.norm(rel[t] - rel[t - 1]) > np.pi:
                    rel[t] = (ref.inv() * rot[t]).as_rotvec()
            rv = gaussian_filter1d(rel, p["smooth_sigma_frames"], axis=0, mode="nearest")
            rot_s = ref * Rotation.from_rotvec(rv)
            # feedforward
            servo = semantics["pose_servos"][f"{side}_wrist_joint"]
            M, I = subtree_inertia(model, side)
            ps = CubicSpline(self.time, pos)
            v, a = ps(self.time, 1), ps(self.time, 2)
            # body-frame angular velocity / acceleration from the smoothed rotation
            dt = self.time[1] - self.time[0]
            w_world = np.stack([(rot_s[min(t + 1, len(rot_s) - 1)] * rot_s[max(t - 1, 0)].inv()).as_rotvec() /
                          ((min(t + 1, len(rot_s) - 1) - max(t - 1, 0)) * dt) for t in range(len(rot_s))])
            w_body = rot_s.inv().apply(w_world)
            w_body = gaussian_filter1d(w_body, 1.0, axis=0, mode="nearest")
            al_body = np.gradient(w_body, dt, axis=0)
            Mtot = M  # held object mass is shared and small; ignored
            pos_cmd = pos + p["ff_vel"] * servo["kd_translation"] / servo["kp_translation"] * v \
                + p["ff_acc"] * Mtot / servo["kp_translation"] * a
            tau = p["ff_vel"] * servo["kd_rotation"] * w_body + p["ff_acc"] * (al_body @ I.T) \
                + p["ff_acc"] * np.cross(w_body, w_body @ I.T)
            rot_cmd = rot_s * Rotation.from_rotvec(tau / servo["kp_rotation"])
            rel_cmd = (ref.inv() * rot_cmd).as_rotvec()
            self.splines[side] = dict(
                names=names, q=CubicSpline(self.time, q), pos=CubicSpline(self.time, pos_cmd),
                rot_ref=ref, rot=CubicSpline(self.time, rel_cmd), lo=lo, hi=hi,
                pos_kin=CubicSpline(self.time, pos), rot_kin=CubicSpline(self.time, (ref.inv() * rot_s).as_rotvec()))

    def targets(self, t):
        t = float(np.clip(t, self.time[0], self.time[-1]))
        out = {}
        for side, s in self.splines.items():
            q = np.clip(s["q"](t), s["lo"], s["hi"])
            out.update({n: float(v) for n, v in zip(s["names"], q)})
            wxyz = (s["rot_ref"] * Rotation.from_rotvec(s["rot"](t))).as_quat(scalar_first=True)
            out[f"{side}_wrist_joint"] = [*map(float, s["pos"](t)), *map(float, wxyz / np.linalg.norm(wxyz))]
        return out

    def object_ref(self, t):
        t = float(np.clip(t, self.time[0], self.time[-1]))
        return np.asarray(self.obj_pos(t)), self.obj_rot0 * Rotation.from_rotvec(self.obj_rot(t))

    def grip(self, side, t):
        """0..1: does this hand hold the object (human contact of thumb and another finger) at time t."""
        t = float(np.clip(t, self.time[0], self.time[-1]))
        return float(np.clip(self.grip_spline[side](t), 0, 1))

    def kinematic_wrist(self, side, t):
        t = float(np.clip(t, self.time[0], self.time[-1]))
        s = self.splines[side]
        return np.asarray(s["pos_kin"](t)), s["rot_ref"] * Rotation.from_rotvec(s["rot_kin"](t))

    def initial(self):
        out = {}
        for side, s in self.splines.items():
            q = np.clip(s["q"](0.0), s["lo"], s["hi"])
            out.update({n: float(v) for n, v in zip(s["names"], q)})
            wxyz = (s["rot_ref"] * Rotation.from_rotvec(s["rot_kin"](0.0))).as_quat(scalar_first=True)
            out[f"{side}_wrist_joint"] = [*map(float, s["pos_kin"](0.0)), *map(float, wxyz)]
        return out
