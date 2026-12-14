"""Contact-aware kinematic retargeting of the human (MANO-21) hand onto the Sharpa Wave hand.

For every 30 Hz reference frame this solves a damped Gauss-Newton least-squares problem over the left wrist
free joint (6 DoF) and the 22 finger joints:

  * keypoint term: the 21 robot keypoints used by the benchmark (wrist frame origin + 20 finger bodies from
    conf/evaluation/hands/sharpa_wave/keypoints.yaml) match the reordered MANO-21 human keypoints;
  * fingertip term: extra weight on the five tips (the strict 3 cm fingertip limit);
  * contact term: with the plate placed at its reference pose, hand collision geoms that penetrate the
    plate are pushed out to a small target penetration (a light squeeze that gives grip force in simulation);
  * temporal term: proximity to the previous frame's solution (smooth, warm-started).

Only MuJoCo and NumPy are used. The output is a plan of wrist poses and finger joint angles per frame.
"""

import numpy as np
import mujoco

# MANO stores wrist, index, middle, pinky, ring, thumb joints and then five tips; the bench reorders them to
# wrist, thumb, index, middle, ring, pinky (four per finger, tip last).
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
KEYPOINT_BODIES = {
    "thumb": ("thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"),
    "index": ("index_PP", "index_MP", "index_DP", "index_fingertip"),
    "middle": ("middle_PP", "middle_MP", "middle_DP", "middle_fingertip"),
    "ring": ("ring_PP", "ring_MP", "ring_DP", "ring_fingertip"),
    "pinky": ("pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"),
}
FINGERTIP_INDICES = (4, 8, 12, 16, 20)


def human_keypoints(joints_m):
    """(T, 21, 3) MANO joints in the bench's wrist + thumb..pinky order."""
    return np.asarray(joints_m)[:, MANO_KEYPOINT_INDICES]


class HandIK:
    """Kinematic model of one hand inside the task scene."""

    def __init__(self, scene_xml_path, side, object_body, object_joint, semantics):
        self.model = mujoco.MjModel.from_xml_path(str(scene_xml_path))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.side = side
        hand = semantics["hands"][side]
        self.wrist_body = m.body(hand["wrist_body"]).id
        local = np.asarray(hand["wrist_frame_in_body"], dtype=float)
        if not np.allclose(local, [0, 0, 0, 1, 0, 0, 0]):
            raise ValueError("This retargeter assumes an identity wrist measurement frame")
        self.wrist_joint = m.joint(hand["arm"]["joints"][0]).id
        self.wrist_qadr = int(m.jnt_qposadr[self.wrist_joint])
        self.wrist_dadr = int(m.jnt_dofadr[self.wrist_joint])
        self.carriage = int(m.jnt_bodyid[self.wrist_joint])
        self.finger_names = list(hand["fingers"]["joints"])
        self.finger_joints = [m.joint(n).id for n in self.finger_names]
        self.finger_qadr = np.array([m.jnt_qposadr[j] for j in self.finger_joints])
        self.finger_dadr = np.array([m.jnt_dofadr[j] for j in self.finger_joints])
        self.finger_lo = np.array([m.jnt_range[j][0] for j in self.finger_joints])
        self.finger_hi = np.array([m.jnt_range[j][1] for j in self.finger_joints])
        self.dofs = np.r_[np.arange(self.wrist_dadr, self.wrist_dadr + 6), self.finger_dadr]
        self.keypoint_bodies = [self.wrist_body] + [m.body(f"{side}_{b}").id
                                                    for f in FINGERS for b in KEYPOINT_BODIES[f]]
        self.object_qadr = int(m.jnt_qposadr[m.joint(object_joint).id])
        self.object_body = m.body(object_body).id
        # geoms of this hand (collision) and of the object
        hand_bodies = set()
        for b in range(m.nbody):
            p = b
            while p and p != self.carriage:
                p = int(m.body_parentid[p])
            if p == self.carriage:
                hand_bodies.add(b)
        self.hand_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in hand_bodies
                           and (m.geom_contype[g] or m.geom_conaffinity[g])}
        self.object_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == self.object_body
                             and (m.geom_contype[g] or m.geom_conaffinity[g])}
        self._jac = np.zeros((3, m.nv))
        # fingertip pad points (bench correspondence, conf/evaluation/hands/sharpa_wave/correspondence.yaml)
        pad_xyz = {"thumb": (0.001396, 0.0, 0.000319)}
        self.pads = [(f"{side}_{f}_fingertip", np.array(pad_xyz.get(f, (0.003567, 0.0, -0.001245))))
                     for f in FINGERS]

    # ------------------------------------------------------------------ state helpers
    def set_state(self, wrist_pose, fingers, object_pose=None):
        q = self.data.qpos
        q[self.wrist_qadr:self.wrist_qadr + 7] = wrist_pose
        q[self.finger_qadr] = fingers
        if object_pose is not None:
            q[self.object_qadr:self.object_qadr + 7] = object_pose

    def get_state(self):
        q = self.data.qpos
        return q[self.wrist_qadr:self.wrist_qadr + 7].copy(), q[self.finger_qadr].copy()

    def keypoints(self):
        return self.data.xpos[self.keypoint_bodies].copy()

    def forward(self):
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def keypoint_jacobian(self):
        rows = []
        for b in self.keypoint_bodies:
            mujoco.mj_jacBody(self.model, self.data, self._jac, None, b)
            rows.append(self._jac[:, self.dofs].copy())
        return np.concatenate(rows, axis=0)          # (63, 28)

    def contacts(self):
        """Penetrating hand-object contacts: list of (dist, jacobian row (28,) of the distance)."""
        m, d = self.model, self.data
        mujoco.mj_collision(m, d)
        out = []
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in self.hand_geoms and g2 in self.object_geoms:
                hand_geom, sign = g1, 1.0     # frame normal points from geom1 to geom2
            elif g2 in self.hand_geoms and g1 in self.object_geoms:
                hand_geom, sign = g2, -1.0
            else:
                continue
            normal = c.frame[:3] * sign       # from hand towards object
            point = c.pos
            mujoco.mj_jac(m, d, self._jac, None, point, int(m.geom_bodyid[hand_geom]))
            # d(dist)/dq: moving the hand point along the normal (towards object) reduces the distance
            row = -(normal @ self._jac[:, self.dofs])
            out.append((float(c.dist), row))
        return out

    def pad_points(self):
        """World positions of the five fingertip pad points and their position Jacobians (5x3x28)."""
        pts, jacs = [], []
        for name, off in self.pads:
            b = self.model.body(name).id
            p = self.data.xpos[b] + self.data.xmat[b].reshape(3, 3) @ off
            mujoco.mj_jac(self.model, self.data, self._jac, None, p, b)
            pts.append(p)
            jacs.append(self._jac[:, self.dofs].copy())
        return np.array(pts), np.array(jacs)

    def integrate(self, delta):
        full = np.zeros(self.model.nv)
        full[self.dofs] = delta
        mujoco.mj_integratePos(self.model, self.data.qpos, full, 1.0)
        q = self.data.qpos
        q[self.finger_qadr] = np.clip(q[self.finger_qadr], self.finger_lo, self.finger_hi)

    # ------------------------------------------------------------------ solver
    def solve_frame(self, target, object_pose, init_wrist, init_fingers, prev=None, *,
                    iters=30, w_tip=2.0, w_contact=4.0, pen_target=0.0015, w_prev=0.05, damping=1e-4,
                    finger_rest=None, w_rest=0.0, contact_targets=None, w_obj=0.0):
        """Least-squares IK for one frame. target: (21, 3) human keypoints.

        contact_targets: list of (finger index 0..4, world point) where the robot pad should touch the object.
        """
        self.set_state(init_wrist, init_fingers, object_pose)
        weights = np.ones(21)
        weights[list(FINGERTIP_INDICES)] = w_tip
        wrow = np.repeat(weights, 3)
        prev_q = None if prev is None else np.r_[prev[0], prev[1]]
        for _ in range(iters):
            self.forward()
            r_kp = (self.keypoints() - target).reshape(-1)
            J_kp = self.keypoint_jacobian()
            blocks_r, blocks_J = [wrow * r_kp], [wrow[:, None] * J_kp]
            if w_contact > 0:
                for dist, row in self.contacts():
                    # penetration deeper than pen_target is penalised (dist is negative inside)
                    if dist < -pen_target:
                        blocks_r.append(np.array([w_contact * (dist + pen_target)]) * 1.0)
                        blocks_J.append(w_contact * row[None, :])
            if contact_targets and w_obj > 0:
                pts, jacs = self.pad_points()
                for k, goal in contact_targets:
                    blocks_r.append(w_obj * (pts[k] - goal))
                    blocks_J.append(w_obj * jacs[k])
            if prev_q is not None and w_prev > 0:
                wp, fp = self.get_state()
                dpos = wp[:3] - prev_q[:3]
                qa, qb = wp[3:], prev_q[3:7]
                dq = np.zeros(3)
                mujoco.mju_subQuat(dq, qa, qb)
                blocks_r.append(w_prev * np.r_[dpos, 0.1 * dq, 0.1 * (fp - prev_q[7:])])
                J = np.eye(28)
                J[3:6, 3:6] *= 0.1
                J[6:, 6:] *= 0.1
                blocks_J.append(w_prev * J)
            if finger_rest is not None and w_rest > 0:
                _, fp = self.get_state()
                blocks_r.append(w_rest * (fp - finger_rest))
                J = np.zeros((22, 28))
                J[:, 6:] = np.eye(22)
                blocks_J.append(w_rest * J)
            r = np.concatenate(blocks_r)
            J = np.concatenate(blocks_J, axis=0)
            H = J.T @ J + damping * np.eye(28)
            step = -np.linalg.solve(H, J.T @ r)
            # trust region
            n = np.linalg.norm(step)
            if n > 0.2:
                step *= 0.2 / n
            self.integrate(step)
            if n < 1e-6:
                break
        self.forward()
        wrist, fingers = self.get_state()
        wrist[3:] /= np.linalg.norm(wrist[3:])
        err = np.linalg.norm(self.keypoints() - target, axis=1)
        pen = min([c[0] for c in self.contacts()], default=0.0)
        return wrist, fingers, err, pen


def initial_wrist_guess(mano_trans, mano_quat_wxyz, side):
    """Robot wrist pose from the MANO wrist through the bench correspondence (no position offset)."""
    from scipy.spatial.transform import Rotation
    axes = {"right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]]),
            "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])}[side]
    r = Rotation.from_quat(mano_quat_wxyz, scalar_first=True).as_matrix() @ axes.T
    return np.r_[mano_trans, Rotation.from_matrix(r).as_quat(scalar_first=True)]


def disk_closest(local, half_thickness=0.005, radius=0.05):
    """Closest point on a disk (normal = local y) surface to a local point, and signed distance."""
    y = local[1]
    rvec = np.array([local[0], 0.0, local[2]])
    r = np.linalg.norm(rvec)
    u = rvec / r if r > 1e-9 else np.array([1.0, 0, 0])
    if r <= radius and abs(y) <= half_thickness:      # inside
        dy, dr = half_thickness - abs(y), radius - r
        if dy < dr:
            return np.array([local[0], np.sign(y or 1.0) * half_thickness, local[2]]), -dy
        return u * radius + np.array([0, y, 0]), -dr
    cy = np.clip(y, -half_thickness, half_thickness)
    cr = min(r, radius)
    c = u * cr + np.array([0, cy, 0])
    return c, float(np.linalg.norm(local - c))


# MANO pad vertices of the bench correspondence (thumb, index, middle, ring, pinky)
MANO_PAD_VERTICES = (766, 327, 442, 578, 694)


def contact_targets_for_frame(verts, obj_pos, obj_quat, near=0.02, press=0.001):
    """Robot pad goals: the plate surface points closest to the human pads that are within `near`."""
    from scipy.spatial.transform import Rotation
    R = Rotation.from_quat(obj_quat, scalar_first=True)
    goals = []
    for k, v in enumerate(MANO_PAD_VERTICES):
        local = R.inv().apply(verts[v] - obj_pos)
        c, dist = disk_closest(local)
        if dist < near:
            # move slightly inside along the outward direction for a light squeeze
            n = local - c
            nn = np.linalg.norm(n)
            n = n / nn if nn > 1e-9 else np.array([0, np.sign(local[1] or 1.0), 0])
            goals.append((k, obj_pos + R.apply(c - press * n)))
    return goals


def retarget(task, side="left", progress=None, w_obj=0.0, near=0.02, press=0.001, **kwargs):
    """Plan over all reference frames: dict with wrist (T,7), fingers (T,22), errors."""
    demo = task.demo
    part = demo.part_order[0]
    obj = demo.objects[part] if part in demo.objects else next(iter(demo.objects.values()))
    ik = HandIK(task.path / "scene.xml", side, obj.root_body, obj.root_joint, task.robot.semantics)
    target = human_keypoints(demo.hands[side].joints_m)
    verts = demo.hands[side].vertices_m
    pos, quat = demo.part_pose(obj.root_part)
    trans = demo.arrays[f"{side}_mano_trans"]
    mquat = demo.arrays[f"{side}_mano_quat"][:, 0]
    T = len(target)
    wrists, fingers = np.zeros((T, 7)), np.zeros((T, len(ik.finger_names)))
    errs, pens = np.zeros((T, 21)), np.zeros(T)
    w0 = initial_wrist_guess(trans[0], mquat[0], side)
    f0 = np.clip(np.full(len(ik.finger_names), 0.3), ik.finger_lo, ik.finger_hi)
    # First frame: solve without contact first (big moves), then with contact.
    w, f, _, _ = ik.solve_frame(target[0], np.r_[pos[0], quat[0]], w0, f0, iters=100, w_contact=0.0)
    prev = None
    n_contacts = np.zeros(T, dtype=int)
    for i in range(T):
        obj_pose = np.r_[pos[i], quat[i]]
        goals = contact_targets_for_frame(verts[i], pos[i], quat[i], near, press) if w_obj > 0 else None
        n_contacts[i] = len(goals or ())
        w, f, e, p = ik.solve_frame(target[i], obj_pose, w, f, prev, iters=40 if i else 100,
                                    contact_targets=goals, w_obj=w_obj, **kwargs)
        # keep quaternion sign continuous
        if i and np.dot(w[3:], wrists[i - 1, 3:]) < 0:
            w[3:] = -w[3:]
        wrists[i], fingers[i], errs[i], pens[i] = w, f, e, p
        prev = (w.copy(), f.copy())
        if progress and i % 50 == 0:
            progress(i, e, p)
    return {"wrist": wrists, "fingers": fingers, "keypoint_error_m": errs, "penetration_m": pens,
            "n_contacts": n_contacts,
            "finger_names": np.array(ik.finger_names), "time_s": np.asarray(demo.time_s)}
