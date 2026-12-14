"""Keypoint retargeting: per-frame damped least-squares IK of the Sharpa Wave hands to the MANO-21 reference.

The 21 scored correspondence points (wrist frame origin + 20 finger body origins, thumb..pinky, base to tip)
are matched to the human MANO-21 keypoints (wrist then per-finger joints, tip last).  The free wrist (6 DoF)
and the 22 finger joints of each hand are solved jointly, warm-started from the previous frame.
"""
import copy
import numpy as np
import mujoco

# MANO stores wrist, index, middle, pinky, ring, thumb joints, then five fingertips (thumb..little).
MANO_TO_BENCH = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
KEYPOINT_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
# Columns: MANO x, y, z axes expressed in the robot wrist frame.
MANO_AXES_IN_WRIST = {
    "right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
    "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float),
}


def quat_to_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def mat_to_quat(m):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(m, float).reshape(9))
    return q / np.linalg.norm(q)


class HandModel:
    """Kinematic view of one hand inside the task scene model."""

    def __init__(self, model, side):
        self.m, self.side = model, side
        self.env_scale = 1.0
        self.self_collision = True
        self.skip_bodies = set()
        self.d = mujoco.MjData(model)
        self.wrist_joint = model.joint(f"{side}_wrist_joint")
        self.wrist_body = model.body(f"{side}_hand_C_MC").id
        self.bodies = [self.wrist_body] + [model.body(f"{side}_{b}").id for f in FINGERS for b in KEYPOINT_BODIES[f]]
        self.finger_joints = [j for j in range(model.njnt)
                              if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
                              and mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j).startswith(side + "_")]
        self.finger_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in self.finger_joints]
        w = self.wrist_joint
        self.wq, self.wv = int(w.qposadr[0]), int(w.dofadr[0])
        self.fq = np.array([model.jnt_qposadr[j] for j in self.finger_joints])
        self.fv = np.array([model.jnt_dofadr[j] for j in self.finger_joints])
        self.dofs = np.concatenate([np.arange(self.wv, self.wv + 6), self.fv])
        root = model.body(f"{side}_wrist_carriage").id
        self.hand_bodies = {b for b in range(model.nbody)
                            if b == root or self._is_below(b, root)}
        self.finger_of_body = {}
        for fi, fname in enumerate(FINGERS):
            for b in range(model.nbody):
                nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
                if nm.startswith(f"{side}_{fname}_"):
                    self.finger_of_body[b] = fi
        self.lo = model.jnt_range[self.finger_joints, 0]
        self.hi = model.jnt_range[self.finger_joints, 1]

    def _is_below(self, b, root):
        while b > 0:
            if b == root:
                return True
            b = self.m.body_parentid[b]
        return False

    def set(self, wrist_pos, wrist_quat, fingers):
        self.d.qpos[self.wq:self.wq + 3] = wrist_pos
        self.d.qpos[self.wq + 3:self.wq + 7] = wrist_quat
        self.d.qpos[self.fq] = fingers
        mujoco.mj_kinematics(self.m, self.d)

    def get(self):
        q = self.d.qpos
        return q[self.wq:self.wq + 3].copy(), q[self.wq + 3:self.wq + 7].copy(), q[self.fq].copy()

    def points(self):
        return self.d.xpos[self.bodies].copy()

    def jac(self):
        mujoco.mj_comPos(self.m, self.d)
        J = np.zeros((3 * len(self.bodies), len(self.dofs)))
        jp = np.zeros((3, self.m.nv))
        for i, b in enumerate(self.bodies):
            mujoco.mj_jac(self.m, self.d, jp, None, self.d.xpos[b], b)
            J[3 * i:3 * i + 3] = jp[:, self.dofs]
        return J

    def contact_rows(self, margin):
        """Rows (J, r) asking every contact that touches this hand to have distance >= margin."""
        m, d = self.m, self.d
        mujoco.mj_fwdPosition(m, d)
        rows, res = [], []
        j1, j2 = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for c in d.contact[:d.ncon]:
            if c.dist >= margin:
                continue
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            h1, h2 = b1 in self.hand_bodies, b2 in self.hand_bodies
            if not (h1 or h2):
                continue
            if h1 and h2 and not self.self_collision:
                continue
            if self.skip_bodies and (b1 in self.skip_bodies or b2 in self.skip_bodies):
                continue
            n = c.frame[:3]
            mujoco.mj_jac(m, d, j1, None, c.pos, b1)
            mujoco.mj_jac(m, d, j2, None, c.pos, b2)
            s = self.env_scale if (b1 == 0 or b2 == 0) else 1.0
            rows.append(s * (n @ (j2 - j1)[:, self.dofs]))
            res.append(s * (margin - c.dist))
        if not rows:
            return np.zeros((0, len(self.dofs))), np.zeros(0), 0.0
        res = np.array(res)
        pen = -min(c.dist for c in d.contact[:d.ncon]
                   if (m.geom_bodyid[c.geom1] in self.hand_bodies) != (m.geom_bodyid[c.geom2] in self.hand_bodies)
                   or self.self_collision and m.geom_bodyid[c.geom1] in self.hand_bodies)
        return np.array(rows), res, float(pen)

    def table_penetration_per_finger(self):
        m, d = self.m, self.d
        mujoco.mj_fwdPosition(m, d)
        tg = m.geom("table").id
        pen = np.zeros(len(FINGERS))
        for c in d.contact[:d.ncon]:
            if tg not in (c.geom1, c.geom2):
                continue
            b = m.geom_bodyid[c.geom2 if c.geom1 == tg else c.geom1]
            if b in self.finger_of_body and c.dist < 0:
                fi = self.finger_of_body[b]
                pen[fi] = max(pen[fi], -c.dist)
        return pen

    def set_objects(self, poses):
        for name, (p, q) in poses.items():
            j = self.m.joint(f"object_{name}_free")
            a = j.qposadr[0]
            self.d.qpos[a:a + 3] = p
            self.d.qpos[a + 3:a + 7] = q

    def step(self, dq):
        full = np.zeros(self.m.nv)
        full[self.dofs] = dq
        mujoco.mj_integratePos(self.m, self.d.qpos, full, 1.0)
        f = self.d.qpos[self.fq]
        self.d.qpos[self.fq] = np.clip(f, self.lo, self.hi)
        mujoco.mj_kinematics(self.m, self.d)


def human_keypoints(demo, side):
    return np.asarray(demo.hands[side].joints_m)[:, MANO_TO_BENCH]


def human_wrist_quat(demo, side):
    qs = np.asarray(demo.hands[side].mano_quat)[:, 0]
    A = MANO_AXES_IN_WRIST[side]
    return np.array([mat_to_quat(quat_to_mat(q) @ A.T) for q in qs])


def table_top(model):
    g = model.geom("table")
    return float(g.pos[2] + g.size[2])


def copy_with_margin(model, margin):
    """IK model whose collision detection reports pairs up to `margin` apart (no effect on dynamics here)."""
    m = copy.deepcopy(model)
    m.geom_margin[:] = margin
    return m


def solve_hand(model, demo, side, iters=60, weights=None, wrist_reg=0.02, prev_reg=0.05, init_fingers=None,
               contact_weight=0.0, margin=0.001, object_poses=None, max_step=0.02, env_scale=1.0,
               repair_iters=20, repair_tol=0.0015, repair_kp=0.05,
               table_clearance=None, self_collision=True, table_lift_iters=0,
               contact_skip=()):
    """Per-frame IK.  With contact_weight > 0, every contact touching the hand (objects at their reference pose,
    table, self) is pushed to distance >= margin.  Returns wrist positions (T,3), wrist quats (T,4),
    finger angles (T,22), per-frame (keypoint, fingertip) mean errors and the finger joint names."""
    if contact_weight > 0:
        model = copy_with_margin(model, 0.01)
    hm = HandModel(model, side)
    hm.env_scale = env_scale
    hm.self_collision = self_collision
    hm.skip_bodies = {b for b in hm.hand_bodies
                      if any(s in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "") for s in contact_skip)}
    target = human_keypoints(demo, side).copy()
    if table_clearance is not None:
        top = table_top(model)
        target[:, :, 2] = np.maximum(target[:, :, 2], top + table_clearance)
    wq0 = human_wrist_quat(demo, side)
    T = len(target)
    w = np.ones(21) if weights is None else np.asarray(weights, float)
    W = np.repeat(np.sqrt(w), 3)
    fingers = np.clip(np.zeros(len(hm.fq)) if init_fingers is None else init_fingers, hm.lo, hm.hi)
    out_p, out_q, out_f, err, pen = [], [], [], [], []
    for t in range(T):
        if object_poses is not None:
            hm.set_objects({k: (v[0][t], v[1][t]) for k, v in object_poses.items()})
        if t == 0:
            hm.set(target[0, 0], wq0[0], fingers)
        lam = 1e-3
        worst = 0.0
        for it in range(iters if t else iters * 4):
            r = (target[t] - hm.points()).reshape(-1)
            J = hm.jac()
            A = (J * W[:, None]).T @ (J * W[:, None])
            g = (J * W[:, None]).T @ (W * r)
            if contact_weight > 0:
                Jc, rc, worst = hm.contact_rows(margin)
                if len(rc):
                    A = A + contact_weight * Jc.T @ Jc
                    g = g + contact_weight * Jc.T @ rc
            reg = np.full(len(hm.dofs), prev_reg * 1e-2)
            reg[:6] = wrist_reg * 1e-2
            dq = np.linalg.solve(A + np.diag(reg + lam), g)
            n = np.linalg.norm(dq)
            if n > max_step:
                dq *= max_step / n
            hm.step(dq)
            if n < 1e-6:
                break
        if table_lift_iters and contact_weight == 0:
            tgt = target[t].copy()
            lifted = np.zeros(len(FINGERS))
            for li in range(table_lift_iters):
                pf = hm.table_penetration_per_finger()
                if pf.max() < 0.001:
                    break
                lifted += pf + 0.002 * (pf > 0)
                tgt = target[t].copy()
                for fi in range(len(FINGERS)):
                    tgt[1 + 4 * fi:5 + 4 * fi, 2] += lifted[fi]
                for it in range(iters):
                    r = (tgt - hm.points()).reshape(-1)
                    J = hm.jac()
                    A = (J * W[:, None]).T @ (J * W[:, None])
                    g = (J * W[:, None]).T @ (W * r)
                    reg = np.full(len(hm.dofs), prev_reg * 1e-2)
                    reg[:6] = wrist_reg * 1e-2
                    dq = np.linalg.solve(A + np.diag(reg + lam), g)
                    hm.step(dq)
                    if np.linalg.norm(dq) < 1e-6:
                        break
            worst = hm.table_penetration_per_finger().max()
        if contact_weight > 0:
            # Repair phase: contacts first, keypoints as a weak secondary objective.
            for it in range(repair_iters):
                Jc, rc, worst = hm.contact_rows(margin)
                if worst < repair_tol or not len(rc):
                    break
                r = (target[t] - hm.points()).reshape(-1)
                J = hm.jac()
                A = np.vstack([Jc, repair_kp * (J * W[:, None])])
                b = np.concatenate([rc, repair_kp * W * r])
                dq = np.linalg.lstsq(A, b, rcond=1e-4)[0]
                hm.step(0.5 * dq)
            worst = hm.contact_rows(margin)[2]
        p, q, f = hm.get()
        e = np.linalg.norm(hm.points() - target[t], axis=1)
        out_p.append(p); out_q.append(q / np.linalg.norm(q)); out_f.append(f)
        err.append((e.mean(), e[[4, 8, 12, 16, 20]].mean(), worst))
    return np.array(out_p), np.array(out_q), np.array(out_f), np.array(err), hm.finger_names
