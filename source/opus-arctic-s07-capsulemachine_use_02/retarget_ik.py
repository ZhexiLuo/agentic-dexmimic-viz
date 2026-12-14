"""Keypoint IK retargeting of MANO hands onto the Sharpa Wave free-wrist robot.

For every 30 Hz reference frame and each participating hand we solve a damped least-squares IK over the
wrist free joint (6 DoF) and the 22 finger joints so that the 21 benchmark keypoint bodies (wrist frame and
PP/MP/DP/fingertip origins, thumb-to-pinky) match the reordered MANO-21 joints. Frames are warm-started
from the previous solution and lightly regularised towards it for temporal smoothness.
"""
import numpy as np
import mujoco

# MANO stores wrist, index, middle, pinky, ring, thumb joints, then thumb/index/middle/ring/little tips.
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
FINGER_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
MANO_AXES = {"right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
             "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)}


def quat_to_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def mat_to_quat(m):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(m, float).reshape(9))
    return q / np.linalg.norm(q)


class HandIK:
    def __init__(self, model, side):
        self.m, self.side = model, side
        self.d = mujoco.MjData(model)
        self.bodies = [model.body(f"{side}_hand_C_MC").id] + [
            model.body(f"{side}_{b}").id for f in FINGERS for b in FINGER_BODIES[f]]
        jfree = model.joint(f"{side}_wrist_joint")
        self.qadr_free, self.dadr_free = jfree.qposadr[0], jfree.dofadr[0]
        names = [model.joint(j).name for j in range(model.njnt)]
        self.finger_joints = [n for n in names if n.startswith(f"{side}_") and n != f"{side}_wrist_joint"]
        self.f_qadr = np.array([model.joint(n).qposadr[0] for n in self.finger_joints])
        self.f_dadr = np.array([model.joint(n).dofadr[0] for n in self.finger_joints])
        self.lo = np.array([model.joint(n).range[0] for n in self.finger_joints])
        self.hi = np.array([model.joint(n).range[1] for n in self.finger_joints])
        self.dofs = np.concatenate([np.arange(self.dadr_free, self.dadr_free + 6), self.f_dadr])
        # weights: wrist 3, other keypoints 1, fingertips 2
        w = np.ones(21)
        w[0] = 3.0
        w[[4, 8, 12, 16, 20]] = 2.0
        self.w = w

    def fk(self, q):
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.bodies].copy()

    def solve(self, q, target, iters=60, prev=None, reg=1e-3, wrist_rot=None, rot_w=0.0):
        m, d = self.m, self.d
        q = q.copy()
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        for it in range(iters):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rows, errs = [], []
            for k, b in enumerate(self.bodies):
                mujoco.mj_jacBody(m, d, jacp, None, b)
                rows.append(self.w[k] * jacp[:, self.dofs])
                errs.append(self.w[k] * (target[k] - d.xpos[b]))
            if wrist_rot is not None and rot_w > 0:
                b = self.bodies[0]
                mujoco.mj_jacBody(m, d, None, jacr, b)
                R = d.xmat[b].reshape(3, 3)
                Re = wrist_rot @ R.T
                qe = mat_to_quat(Re)
                if qe[0] < 0:
                    qe = -qe
                ang = 2 * np.arccos(np.clip(qe[0], -1, 1))
                axis = qe[1:] / (np.linalg.norm(qe[1:]) + 1e-12)
                rows.append(rot_w * jacr[:, self.dofs])
                errs.append(rot_w * axis * ang)
            J = np.vstack(rows)
            e = np.concatenate(errs)
            H = J.T @ J + reg * np.eye(len(self.dofs))
            g = J.T @ e
            if prev is not None:
                # pull finger joints towards the previous frame (smoothness)
                dq_prev = np.zeros(len(self.dofs))
                dq_prev[6:] = prev[self.f_qadr] - q[self.f_qadr]
                H[6:, 6:] += 2e-3 * np.eye(len(self.f_qadr))
                g[6:] += 2e-3 * dq_prev[6:]
            dx = np.linalg.solve(H, g)
            full = np.zeros(m.nv)
            full[self.dofs] = dx
            mujoco.mj_integratePos(m, q, full, 1.0)
            q[self.f_qadr] = np.clip(q[self.f_qadr], self.lo, self.hi)
            if np.linalg.norm(dx) < 1e-5:
                break
        return q

    def errors(self, q, target):
        p = self.fk(q)
        e = np.linalg.norm(p - target, axis=1)
        return e.mean(), e[[4, 8, 12, 16, 20]].mean()


def retarget(model, demo, sides, init_q=None, iters=60, lead=None, lid=None):
    """Return dict side -> (wrist pose (T,7), finger q (T,22)), and per-frame errors."""
    T = len(demo.time_s)
    out = {}
    for side in sides:
        ik = HandIK(model, side)
        ref = np.asarray(demo.hands[side].joints_m)[:, MANO_KEYPOINT_INDICES]
        human = ref
        if lead is not None:
            ref = object_lead_targets(model, demo, side, **lead)
        if lid is not None and side in lid:
            ref, _, _ = lid_drive_targets(model, demo, side, ref, **lid[side])
        mano_rot = np.asarray(demo.hands[side].mano_quat)[:, 0]
        q = model.qpos0.copy() if init_q is None else init_q.copy()
        poses = np.zeros((T, 7))
        fq = np.zeros((T, len(ik.f_qadr)))
        errs = np.zeros((T, 2))
        prev = None
        for t in range(T):
            Rw = quat_to_mat(mano_rot[t]) @ MANO_AXES[side].T
            if t == 0:
                q[ik.qadr_free:ik.qadr_free + 3] = ref[0, 0]
                q[ik.qadr_free + 3:ik.qadr_free + 7] = mat_to_quat(Rw)
            q = ik.solve(q, ref[t], iters=iters if t else 200, prev=prev, wrist_rot=Rw, rot_w=0.02)
            prev = q.copy()
            poses[t] = q[ik.qadr_free:ik.qadr_free + 7]
            fq[t] = q[ik.f_qadr]
            errs[t] = ik.errors(q, human[t])
        out[side] = {"wrist": poses, "fingers": fq, "joint_names": ik.finger_joints, "errors": errs}
    return out


def part_points(model, body_name, max_points=1500):
    """Collision-mesh vertices of a body in its local frame (subsampled)."""
    b = model.body(body_name).id
    vs = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == b and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and (
                model.geom_contype[g] | model.geom_conaffinity[g]):
            mid = model.geom_dataid[g]
            a, n = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
            v = model.mesh_vert[a:a + n]
            vs.append(v @ quat_to_mat(model.geom_quat[g]).T + model.geom_pos[g])
    V = np.vstack(vs)
    if len(V) > max_points:
        V = V[np.random.default_rng(0).choice(len(V), max_points, replace=False)]
    return V


def object_lead_targets(model, demo, side, lead_frames=3, radius=0.02, parts=("top", "bottom"), gains=None):
    """Keypoint targets (T,21,3) with contact points carried ahead along the reference part motion.

    A human keypoint within `radius` of a part surface is expressed in that part's frame at frame t and mapped to
    world with the part pose at t + lead_frames, so that a finger on the pushing side drives the part along its
    reference trajectory (instead of trailing behind the compliant servo response).
    """
    gains = gains or {}
    ref = np.asarray(demo.hands[side].joints_m)[:, MANO_KEYPOINT_INDICES].copy()
    out = ref.copy()
    T = len(ref)
    pts = {p: part_points(model, f"object_{p}") for p in parts}
    poses = {p: demo.part_pose(p) for p in parts}
    for t in range(T):
        best = np.full(21, np.inf)
        for p in parts:
            pos, quat = poses[p]
            R = quat_to_mat(quat[t])
            W = pts[p] @ R.T + pos[t]
            dist = np.min(np.linalg.norm(W[None, :, :] - ref[t][:, None, :], axis=2), axis=1)
            t2 = min(t + int(gains.get(p, lead_frames)), T - 1)
            R2 = quat_to_mat(quat[t2])
            moved = (ref[t] - pos[t]) @ R @ R2.T + pos[t2]
            w = np.clip((radius - dist) / (0.5 * radius), 0, 1)
            sel = dist < best
            w = np.where(sel, w, 0)
            out[t] = np.where(sel[:, None], (1 - w[:, None]) * ref[t] + w[:, None] * moved, out[t])
            best = np.minimum(best, dist)
    return out


def lid_drive_targets(model, demo, side, targets, lead_frames=4, behind=0.006, rate_on=0.5,
                      open_tip=4, close_tip=8, pad=6, blend=4, mode="radial", press=0.008):
    """Override fingertip targets so that a finger drives the hinged lid along its reference angle.

    The lid ('top' part) rotates about its body z axis.  At its free edge we pick the face that trails the
    opening motion (pushing face for opening) and the face that leads it (pushing face for closing).  While the
    reference hinge opens (closes), the `open_tip` (`close_tip`) keypoint target is placed `behind` that face in
    the lid frame, at the lid pose `lead_frames` ahead, so the finger pushes the lid along its trajectory.
    Returns the modified targets and the per-frame weights used.
    """
    V = part_points(model, "object_top")
    axis = model.jnt_axis[model.joint("object_hinge").id]
    r = np.linalg.norm(V[:, :2], axis=1)
    edge = V[r > 0.85 * r.max()]
    pe = edge.mean(0)
    vdir = np.cross(axis, pe)            # opening motion direction of the free edge (positive hinge)
    vdir[2] = 0
    vdir /= np.linalg.norm(vdir)
    s = edge @ vdir
    p_open = edge[np.argmin(s)] - behind * vdir     # behind the trailing face
    if mode == "radial":
        # the trailing face is recessed into the body: press radially into the free tip and drag it by friction
        tip = V[np.argmax(r)].copy()
        radial = np.array([tip[0], tip[1], 0.0]) / np.linalg.norm(tip[:2])
        p_open = tip - press * radial
        p_close = p_open.copy()
    p_close = edge[np.argmax(s)] + behind * vdir    # in front of the leading face
    h = np.asarray(demo.arrays["joint_hinge_rad"])
    dt = np.diff(np.asarray(demo.time_s)).mean()
    hv = np.gradient(np.convolve(np.pad(h, 2, mode="edge"), np.ones(5) / 5, mode="valid"), dt)
    T = len(h)
    w_open = np.zeros(T)
    w_close = np.zeros(T)
    for t in range(T):
        lo, hi = max(0, t - pad), min(T, t + pad + 1)
        if hv[t] > rate_on:
            w_open[max(0, t - pad):t + 1] = 1
        if hv[t] < -rate_on:
            w_close[max(0, t - pad):t + 1] = 1
    k = np.ones(2 * blend + 1) / (2 * blend + 1)
    w_open = np.convolve(np.pad(w_open, blend, mode="edge"), k, mode="valid")
    w_close = np.convolve(np.pad(w_close, blend, mode="edge"), k, mode="valid")
    out = targets.copy()
    pos, quat = demo.part_pose("top")
    for t in range(T):
        t2 = min(t + lead_frames, T - 1)
        R2 = quat_to_mat(quat[t2])
        for w, p, tip in ((w_open[t], p_open, open_tip), (w_close[t], p_close, close_tip)):
            if w > 0:
                goal = pos[t2] + R2 @ p
                delta = w * (goal - out[t, tip])
                out[t, tip] += delta
                out[t, tip - 1] += 0.5 * delta     # drag the distal joint along
    return out, w_open, w_close
