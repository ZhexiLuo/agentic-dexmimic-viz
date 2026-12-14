"""Contact-aware keypoint IK retargeting of MANO-21 hand references onto the Sharpa Wave hands (vw_free wrist).

For every reference frame and participating hand, a damped Gauss-Newton (Levenberg-Marquardt) solve over the
6-DoF free wrist and the 22 finger joints minimises the weighted distance between 21 robot keypoints (wrist frame
origin + finger body origins, i.e. the benchmark keypoint map) and the 21 reordered MANO joints, plus penalty rows
that push robot geoms out of the table, of non-grasped objects and of the other fingers of the same hand. Objects
are placed at their reference pose of that frame. Penetration into a grasped object is tolerated up to a limit so
that position servos squeeze it. Warm-started from the previous frame; finger joints clamped to their ranges.
Only MuJoCo + NumPy are used.
"""

import mujoco
import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
KEYPOINT_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
# MANO stores wrist, index, middle, pinky, ring, thumb joints, then five tips (thumb..little).
MANO_TO_BENCH = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
TIP_IDS = (4, 8, 12, 16, 20)
# MANO axes in the wrist measurement frame (benchmark correspondence; used only for the initial guess).
MANO_AXES = {"right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
             "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)}
DETECT_MARGIN = 0.01


def quat_to_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def mat_to_quat(m):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(m, float).reshape(9))
    return q / np.linalg.norm(q)


def ik_model(model):
    """A copy of the scene model whose collision geoms report contacts within DETECT_MARGIN."""
    m = mujoco.MjModel.from_xml_string(model) if isinstance(model, str) else model
    m.geom_margin[:] = np.where(m.geom_contype + m.geom_conaffinity > 0, DETECT_MARGIN, 0.0)
    return m


class HandIK:
    def __init__(self, model, side, finger_joint_names, cfg=None):
        cfg = cfg or {}
        self.m, self.side = model, side
        self.d = mujoco.MjData(model)
        self.wrist_joint = model.joint(f"{side}_wrist_joint")
        self.qadr = int(self.wrist_joint.qposadr[0])
        self.vadr = int(self.wrist_joint.dofadr[0])
        self.wrist_body = model.body(f"{side}_hand_C_MC").id
        self.bodies = [self.wrist_body] + [model.body(f"{side}_{b}").id for f in FINGERS for b in KEYPOINT_BODIES[f]]
        self.fj = [model.joint(n) for n in finger_joint_names]
        self.fq = np.array([int(j.qposadr[0]) for j in self.fj])
        self.fv = np.array([int(j.dofadr[0]) for j in self.fj])
        self.lo = np.array([j.range[0] for j in self.fj])
        self.hi = np.array([j.range[1] for j in self.fj])
        self.cols = np.concatenate([np.arange(self.vadr, self.vadr + 6), self.fv])
        # bodies of this hand (subtree of the wrist carriage)
        root = model.body(f"{side}_wrist_carriage").id
        self.hand_bodies = set()
        for b in range(model.nbody):
            p = b
            while p and p != root:
                p = int(model.body_parentid[p])
            if p == root:
                self.hand_bodies.add(b)
        self.obj_bodies = {n: model.body(f"object_{n}").id for n in cfg.get("objects", [])}
        w = np.ones(21)
        w[list(TIP_IDS)] = cfg.get("tip_weight", 2.0)
        w[0] = cfg.get("wrist_weight", 1.5)
        self.w = w
        self.w_col = cfg.get("collision_weight", 10.0)
        self.max_step = cfg.get("max_step", 0.05)
        self.clear = {"table": cfg.get("table_clear", 0.002), "object": cfg.get("object_clear", 0.003),
                      "self": cfg.get("self_clear", 0.0005)}
        # other hand parked away so it never collides
        other = "right" if side == "left" else "left"
        oa = int(model.joint(f"{other}_wrist_joint").qposadr[0])
        self.d.qpos[oa:oa + 7] = [0, 2.0 if other == "right" else -2.0, 2.0, 1, 0, 0, 0]

    def set_objects(self, poses):
        for name, (p, q) in poses.items():
            a = int(self.m.joint(f"object_{name}_free").qposadr[0])
            self.d.qpos[a:a + 3] = p
            self.d.qpos[a + 3:a + 7] = q

    def init_from_mano(self, wrist_pos, mano_rot):
        self.d.qpos[self.qadr:self.qadr + 3] = wrist_pos
        self.d.qpos[self.qadr + 3:self.qadr + 7] = mat_to_quat(mano_rot @ MANO_AXES[self.side].T)
        self.d.qpos[self.fq] = np.clip(0.0, self.lo, self.hi)

    def _contact_rows(self, grasp_allow):
        """Rows (J, e) so that J dq >= e pushes penetrating geoms apart; grasp_allow: {object body: min dist}."""
        m, d = self.m, self.d
        rows, rhs = [], []
        j1 = np.zeros((3, m.nv))
        j2 = np.zeros((3, m.nv))
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            h1, h2 = b1 in self.hand_bodies, b2 in self.hand_bodies
            if not (h1 or h2):
                continue
            if h1 and h2:
                target = self.clear["self"]
            else:
                other = b2 if h1 else b1
                if other == 0:
                    target = self.clear["table"]
                elif other in grasp_allow:
                    target = grasp_allow[other]
                elif other in self.obj_bodies.values():
                    target = self.clear["object"]
                else:
                    continue
            if c.dist >= target:
                continue
            n = c.frame[:3]  # normal from geom1 to geom2
            mujoco.mj_jac(m, d, j1, None, c.pos, b1)
            mujoco.mj_jac(m, d, j2, None, c.pos, b2)
            J = n @ (j2 - j1)
            rows.append(J[self.cols])
            rhs.append(target - c.dist)
        return rows, rhs

    def solve(self, target, iters=30, lam=1e-3, reg=1e-3, q_prev=None, grasp_allow=None, collide=True):
        m, d = self.m, self.d
        jp = np.zeros((3, m.nv))
        sw = np.sqrt(self.w)
        grasp_allow = grasp_allow or {}
        for it in range(iters):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            err = (target - d.xpos[self.bodies])
            J = np.zeros((63, len(self.cols)))
            for k, b in enumerate(self.bodies):
                mujoco.mj_jacBody(m, d, jp, None, b)
                J[3 * k:3 * k + 3] = jp[:, self.cols] * sw[k]
            e = (err * sw[:, None]).reshape(-1)
            if collide:
                mujoco.mj_collision(m, d)
                rows, rhs = self._contact_rows(grasp_allow)
                if rows:
                    J = np.vstack([J, self.w_col * np.array(rows)])
                    e = np.concatenate([e, self.w_col * np.array(rhs)])
            H = J.T @ J + lam * np.eye(J.shape[1])
            g = J.T @ e
            if q_prev is not None:
                H[6:, 6:] += reg * np.eye(len(self.fq))
                g[6:] += reg * (q_prev - d.qpos[self.fq])
            dq = np.linalg.solve(H, g)
            nrm = np.abs(dq).max()
            if nrm > self.max_step:
                dq *= self.max_step / nrm
            v = np.zeros(m.nv)
            v[self.cols] = dq
            mujoco.mj_integratePos(m, d.qpos, v, 1.0)
            d.qpos[self.fq] = np.clip(d.qpos[self.fq], self.lo, self.hi)
            if np.abs(dq).max() < 1e-6:
                break
        mujoco.mj_kinematics(m, d)
        err = np.linalg.norm(target - d.xpos[self.bodies], axis=1)
        pose = d.qpos[self.qadr:self.qadr + 7].copy()
        return pose, d.qpos[self.fq].copy(), err.mean(), err[list(TIP_IDS)].mean()


def retarget(model, demo, side, finger_joint_names, cfg=None, grasp=None, iters_first=200, iters=40):
    """Returns wrist poses (T,7), finger joints (T,22), keypoint err (T,), tip err (T,).

    grasp: optional (object name, t_on, t_off, min_dist) during which penetration into that object down to
    -min_dist is tolerated.
    """
    cfg = dict(cfg or {})
    cfg["objects"] = list(demo.part_order)
    h = demo.hands[side]
    t = np.asarray(demo.time_s)
    targets = np.asarray(h.joints_m)[:, MANO_TO_BENCH]
    rot = np.asarray(h.mano_quat)
    ik = HandIK(model, side, finger_joint_names, cfg)
    parts = {n: demo.part_pose(n) for n in demo.part_order}
    q0 = rot[0, 0] if rot.ndim == 3 else rot[0]
    ik.init_from_mano(targets[0, 0], quat_to_mat(q0))
    mano_targets = targets.copy()
    anchor = cfg.get("anchor")
    if anchor:
        targets = anchored_targets(model, ik, targets, t, parts[anchor["part"]], anchor, iters_first, iters)
        ik.init_from_mano(targets[0, 0], quat_to_mat(q0))
    poses, fingers, ek, et = [], [], [], []
    prev = None
    collide = cfg.get("collide", True)
    for i in range(len(targets)):
        ik.set_objects({n: (p[i], q[i]) for n, (p, q) in parts.items()})
        allow = {}
        if grasp and grasp[1] <= t[i] <= grasp[2]:
            allow[ik.obj_bodies[grasp[0]]] = -grasp[3]
        p, f, _, _ = ik.solve(targets[i], iters=iters_first if i == 0 else iters, q_prev=prev,
                              grasp_allow=allow, collide=collide)
        e = np.linalg.norm(mano_targets[i] - ik.d.xpos[ik.bodies], axis=1)
        a, b = e.mean(), e[list(TIP_IDS)].mean()
        prev = f
        poses.append(p); fingers.append(f); ek.append(a); et.append(b)
    return np.array(poses), np.array(fingers), np.array(ek), np.array(et)


def _rot(q):
    return quat_to_mat(q)


def anchored_targets(model, ik, targets, t, part_pose, anchor, iters_first, iters):
    """Blend MANO keypoint targets with a fixed object-relative robot grasp during the held phase.

    Pass 1 (collision-free IK) gives robot keypoints; expressed in the object frame and averaged over
    [t0, t1] they form the anchor grasp. Targets become (1 - a) MANO + a (object pose * anchor), with `a`
    ramping in/out smoothly, so the grasp stays consistent relative to the object while staying near the human.
    """
    pos, quat = part_pose
    K = []
    prev = None
    for i in range(len(targets)):
        _, f, _, _ = ik.solve(targets[i], iters=iters_first if i == 0 else iters, q_prev=prev, collide=False)
        prev = f
        R = _rot(quat[i])
        K.append((R.T @ (ik.d.xpos[ik.bodies] - pos[i]).T).T)
    K = np.array(K)
    sel = (t >= anchor["t0"]) & (t <= anchor["t1"])
    A = K[sel].mean(0)
    ramp = anchor.get("ramp", 0.3)
    a = np.minimum(np.clip((t - (anchor["t0"] - ramp)) / ramp, 0, 1), np.clip(((anchor["t1"] + ramp) - t) / ramp, 0, 1))
    a = a * a * (3 - 2 * a) * anchor["alpha"]
    out = targets.copy()
    for i in range(len(targets)):
        if a[i] > 0:
            g = (_rot(quat[i]) @ A.T).T + pos[i]
            out[i] = (1 - a[i]) * targets[i] + a[i] * g
    return out
