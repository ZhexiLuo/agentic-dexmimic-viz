"""Keypoint IK retargeting: per-frame damped Gauss-Newton on the task MuJoCo model.

For each participating hand, the free wrist pose and 22 finger joints are solved so that the robot's
21 benchmark keypoints (wrist frame + 20 finger body origins) match the MANO-21 reference keypoints.
Output: plan.npz with per-frame wrist poses (xyz + wxyz) and finger joint positions.
"""
import numpy as np
import mujoco

# MANO order (wrist, index, middle, pinky, ring, thumb, tips) -> wrist, thumb..pinky with tips last per finger.
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
KP_BODIES = {"thumb": ["MC", "PP", "DP", "fingertip"]}
for _f in FINGERS[1:]:
    KP_BODIES[_f] = ["PP", "MP", "DP", "fingertip"]
MANO_AXES = {"right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
             "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)}


def body_mesh(model, part):
    """Visual mesh of an object part in its body frame (compiled mesh vertices + geom pose)."""
    g = model.geom(part + "_visual")
    mid = int(g.dataid[0])
    va, vn = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
    fa, fn = model.mesh_faceadr[mid], model.mesh_facenum[mid]
    R = quat_to_mat(model.geom_quat[g.id])
    verts = model.mesh_vert[va:va + vn].astype(float) @ R.T + model.geom_pos[g.id]
    return verts, model.mesh_face[fa:fa + fn].copy()


def keypoint_bodies(side):
    return [f"{side}_hand_C_MC"] + [f"{side}_{f}_{b}" for f in FINGERS for b in KP_BODIES[f]]


def mat_to_quat(m):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(m, float).reshape(9))
    return q


def quat_to_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


class HandIK:
    def __init__(self, model, side, weights=None):
        self.m, self.side = model, side
        self.d = mujoco.MjData(model)
        self.bodies = [model.body(n).id for n in keypoint_bodies(side)]
        wj = model.joint(f"{side}_wrist_joint")
        self.qadr, self.vadr = int(wj.qposadr[0]), int(wj.dofadr[0])
        names = [model.joint(j).name for j in range(model.njnt)]
        self.fjoints = [j for j in range(model.njnt) if names[j].startswith(side + "_") and model.jnt_type[j] == 3]
        self.fq = np.array([model.jnt_qposadr[j] for j in self.fjoints])
        self.fv = np.array([model.jnt_dofadr[j] for j in self.fjoints])
        self.lo = model.jnt_range[self.fjoints, 0].copy()
        self.hi = model.jnt_range[self.fjoints, 1].copy()
        self.dofs = np.concatenate([np.arange(self.vadr, self.vadr + 6), self.fv])
        w = np.ones(21)
        w[[4, 8, 12, 16, 20]] = 2.0
        self.w = w if weights is None else weights

    def table_penetration(self, qpos):
        """Deepest penetration (m) of this hand's geoms into the table at qpos."""
        self.d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_collision(self.m, self.d)
        table = self.m.geom("table").id
        worst = 0.0
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if table in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == table else c.geom1
                if self.m.body(self.m.geom_bodyid[other]).name.startswith(self.side + "_"):
                    worst = max(worst, -c.dist)
        return worst

    def fk(self, qpos):
        self.d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.xpos[self.bodies].copy()

    def solve(self, qpos, target, iters=30, prev=None, reg=1e-3, damp=1e-4, zmin=None, zw=30.0, extra=None):
        """extra: list of (keypoint index, world target, weight) contact objectives on top of the keypoints."""
        q = qpos.copy()
        nv = self.m.nv
        jp = np.zeros((3, nv))
        for _ in range(iters):
            p = self.fk(q)
            err = (target - p)
            J = []
            for b in self.bodies:
                mujoco.mj_jacBody(self.m, self.d, jp, None, b)
                J.append(jp[:, self.dofs].copy())
            J = np.concatenate(J)  # (63, 28)
            W = np.repeat(self.w, 3)
            if extra:
                J = np.concatenate([J] + [J[3 * i:3 * i + 3] for i, _, _ in extra])
                err = np.concatenate([err] + [(tg - p[i])[None] for i, tg, _ in extra])
                W = np.concatenate([W] + [np.full(3, w) for _, _, w in extra])
            if zmin is not None:  # keep keypoint bodies above the table top (one-sided penalty)
                low = p[:, 2] < zmin
                err[:21][low, 2] = zmin - p[low, 2]
                W = W.copy()
                W[np.flatnonzero(low) * 3 + 2] = zw
            e = err.reshape(-1)
            H = J.T @ (W[:, None] * J) + damp * np.eye(len(self.dofs))
            g = J.T @ (W * e)
            if prev is not None and len(self.dofs) == 6 + len(self.fv):  # regularize fingers toward previous frame
                H[6:, 6:] += reg * np.eye(len(self.fv))
                g[6:] += reg * (prev[self.fq] - q[self.fq])
            dx = np.linalg.solve(H, g)
            dv = np.zeros(nv)
            dv[self.dofs] = dx
            mujoco.mj_integratePos(self.m, q, dv, 1.0)
            q[self.fq] = np.clip(q[self.fq], self.lo, self.hi)
            if np.abs(dx).max() < 1e-6:
                break
        return q, np.linalg.norm(target - self.fk(q), axis=1)


TIP_KP = (4, 8, 12, 16, 20)  # thumb..pinky fingertip keypoints


def settle_transforms(task, model, seconds=0.5):
    """World rigid transforms (R, p_settled, p_ref0) from each part's reference frame-0 pose to where it comes to rest
    on the table when simulated alone (hands moved far away); the reference poses float a few mm above the table."""
    from scipy.spatial.transform import Rotation
    d = mujoco.MjData(model)
    st = task.initial_object_state["object_roots"]
    for j in range(model.njnt):
        if model.jnt_type[j] == 0 and model.joint(j).name.endswith("_wrist_joint"):
            a = model.jnt_qposadr[j]
            d.qpos[a:a + 7] = [0, 0, 3.0 + j, 1, 0, 0, 0]
    for part, pose in st.items():
        a = model.joint(f"object_{part}_free").qposadr[0]
        d.qpos[a:a + 7] = pose
    for _ in range(int(seconds / model.opt.timestep)):
        d.qvel[:] = np.where(np.arange(model.nv) >= 0, d.qvel, 0)
        mujoco.mj_step(model, d)
    out = {}
    for part, pose in st.items():
        a = model.joint(f"object_{part}_free").qposadr[0]
        r = Rotation.from_quat(d.qpos[a + 3:a + 7], scalar_first=True) * Rotation.from_quat(pose[3:], scalar_first=True).inv()
        out[part] = (r, d.qpos[a:a + 3].copy(), np.asarray(pose[:3]))
    return out


def contact_targets(task, model, side, cfg):
    """Per frame and finger: (weight, world point) pushing the robot fingertip `depth` into the object surface
    nearest to the human fingertip, gated by the human fingertip-surface distance."""
    import trimesh
    from scipy.spatial import cKDTree
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation
    demo = task.demo
    tips = human_keypoints(task, side)[:, TIP_KP]
    T = len(tips)
    best_d = np.full((T, 5), np.inf)
    best_p = np.zeros((T, 5, 3))
    settle = settle_transforms(task, model) if cfg.get("settled") else {}
    for part in cfg.get("parts", demo.part_order):
        verts, faces_ = body_mesh(model, part)
        mesh = trimesh.Trimesh(verts, faces_, process=False)
        samples, faces = trimesh.sample.sample_surface_even(mesh, 30000, seed=0)
        normals = mesh.face_normals[faces]
        tree = cKDTree(samples)
        pos, quat = demo.part_pose(part)
        if part in settle:  # contact against the settled object: apply the rest offset to the whole trajectory
            re, p_s, p_0 = settle[part]
            pos = re.apply(pos - p_0) + p_s
            quat = (re * Rotation.from_quat(quat, scalar_first=True)).as_quat(scalar_first=True)
        for t in range(T):
            r = Rotation.from_quat(quat[t], scalar_first=True)
            local = r.inv().apply(tips[t] - pos[t])
            dist, idx = tree.query(local)
            cp, normal = samples[idx], normals[idx]
            # signed: inside points have the tip on the inner side of the face
            inside = np.einsum("ij,ij->i", local - cp, normal) < 0
            dist = np.where(inside, -dist, dist)
            world = r.apply(cp - cfg["depth_m"] * normal) + pos[t]
            better = dist < best_d[t]
            best_d[t][better], best_p[t][better] = dist[better], world[better]
    d0, width = cfg["d_on_m"], cfg["d_width_m"]
    gate = np.clip((d0 + width - best_d) / width, 0.0, 1.0)
    gate = gaussian_filter1d(gate, cfg.get("sigma", 1.0), axis=0, mode="nearest")
    return gate * cfg["weight"], best_p, best_d


def human_keypoints(task, side):
    return np.asarray(task.demo.hands[side].joints_m)[:, MANO_KEYPOINT_INDICES]


def retarget(task, model, sides, clearance=0.018, contact=None, clearance_lift=0.003):
    """Returns dict side -> (wrist pose [T,7], finger q [T,22], finger joint names, per-frame errors)."""
    out = {}
    for side in sides:
        ik = HandIK(model, side)
        kp = human_keypoints(task, side)
        hand = task.demo.hands[side]
        T = len(kp)
        q = model.qpos0.copy()
        # initial wrist orientation from the MANO wrist rotation and the bench's axis correspondence
        Rm = quat_to_mat(np.asarray(hand.mano_quat)[0, 0])
        q[ik.qadr:ik.qadr + 3] = kp[0, 0]
        q[ik.qadr + 3:ik.qadr + 7] = mat_to_quat(Rm @ MANO_AXES[side].T)
        poses, fingers, errs = np.zeros((T, 7)), np.zeros((T, len(ik.fq))), np.zeros((T, 21))
        ctw = None
        if contact and contact.get(side):
            ctw, ctp, _ = contact_targets(task, model, side, contact[side])
        prev = None
        table = task.demo.environment.get("table")
        zmin = None if table is None else table["pos_m"][2] + table["size_m"][2] / 2 + clearance
        for t in range(T):
            extra = None if ctw is None else [(TIP_KP[f], ctp[t, f], ctw[t, f]) for f in range(5) if ctw[t, f] > 1e-3]
            q, e = ik.solve(q, kp[t], iters=200 if t == 0 else 40, prev=prev, zmin=zmin, extra=extra)
            pen = ik.table_penetration(q)
            if pen > 0:  # lift the whole hand out of the table, keeping the clearance margin
                q[ik.qadr + 2] += pen + clearance_lift
                e = np.linalg.norm(kp[t] - ik.fk(q), axis=1)
            prev = q.copy()
            poses[t] = q[ik.qadr:ik.qadr + 7]
            fingers[t] = q[ik.fq]
            errs[t] = e
        names = [model.joint(j).name for j in ik.fjoints]
        out[side] = (poses, fingers, names, errs)
    return out


def squeeze_fingers(task, model, plan, side, cfg):
    """Finger targets that squeeze the handled object: with the wrist fixed to the fidelity plan, each fingertip whose
    human counterpart touches `cfg["part"]` is pulled toward the object-frame centroid of the human contact fingertips
    (inside the object), so the position servos press the fingers onto opposite sides of it."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation
    part = cfg["part"]
    tips = human_keypoints(task, side)[:, TIP_KP]
    pos, quat = task.demo.part_pose(part)
    rots = Rotation.from_quat(quat, scalar_first=True)
    T = len(tips)
    verts = body_mesh(model, part)[0][::2]
    local = np.stack([rots[t].inv().apply(tips[t] - pos[t]) for t in range(T)])          # (T,5,3)
    dist = np.linalg.norm(local[:, :, None] - verts[None, None], axis=-1).min(-1)          # (T,5)
    gate = np.clip((cfg["d_on_m"] + cfg["d_width_m"] - dist) / cfg["d_width_m"], 0, 1)
    gate = gaussian_filter1d(gate, cfg.get("sigma", 2.0), axis=0, mode="nearest")
    w = gate.sum()
    center = (local * gate[..., None]).sum((0, 1)) / max(w, 1e-9)
    if "center_offset" in cfg:
        center = center + np.asarray(cfg["center_offset"])
    ik = HandIK(model, side)
    ik.dofs = ik.fv  # fingers only
    out = plan[f"{side}_fingers"].copy()
    q = model.qpos0.copy()
    for t in range(T):
        if gate[t].max() < 1e-3:
            continue
        q[ik.qadr:ik.qadr + 7] = plan[f"{side}_wrist"][t]
        q[ik.fq] = plan[f"{side}_fingers"][t]
        c_world = rots[t].apply(center) + pos[t]
        tgt = ik.fk(q)  # keep non-tip keypoints where they are (weak), pull gated tips to the centre
        extra = [(TIP_KP[f], c_world, cfg["weight"] * gate[t, f]) for f in range(5) if gate[t, f] > 1e-3]
        qs, _ = ik.solve(q, tgt, iters=40, extra=extra)
        out[t] = qs[ik.fq]
    return out, gate, center
