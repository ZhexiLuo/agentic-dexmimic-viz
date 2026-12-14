"""Kinematic retargeting of the MANO reference onto the Sharpa Wave hands.

Per 30 Hz frame and hand, a damped Gauss-Newton IK on the MuJoCo task model fits the free wrist pose (6 DoF)
and the 22 finger joints to the 21 benchmark hand keypoints (wrist frame origin + 4 points per finger,
MANO joints reordered thumb..pinky), warm-started from the previous frame for temporal coherence.
An optional grasp-tightening term pulls fingertips slightly into the object surface when the human
fingertip is in contact, so the physical hand produces squeeze force.
"""

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

# MANO joints_m order: wrist, index1-3, middle1-3, pinky1-3, ring1-3, thumb1-3, tips thumb..little.
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
KEYPOINT_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
TIP_IDX = [4, 8, 12, 16, 20]
# Bench fingertip correspondence: MANO pad vertices and robot pad points in the fingertip body frames.
MANO_PAD_VERTICES = [766, 327, 442, 578, 694]
PAD_POINTS = {"thumb": np.array([0.001396, 0.0, 0.000319]), "index": np.array([0.003567, 0.0, -0.001245]),
              "middle": np.array([0.003567, 0.0, -0.001245]), "ring": np.array([0.003567, 0.0, -0.001245]),
              "pinky": np.array([0.003567, 0.0, -0.001245])}
MANO_AXES = {"right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
             "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)}


def human_keypoints(task, side):
    return np.asarray(task.demo.hands[side].joints_m)[:, MANO_KEYPOINT_INDICES]


def mano_wrist_pose(task, side):
    """Wrist measurement-frame pose implied by the bench MANO correspondence (pos, wxyz)."""
    h = task.demo.hands[side]
    rm = R.from_quat(np.asarray(h.mano_quat)[:, 0], scalar_first=True).as_matrix()
    rw = rm @ MANO_AXES[side].T
    return np.asarray(h.mano_trans, float), R.from_matrix(rw).as_quat(scalar_first=True)


class HandIK:
    def __init__(self, model, side):
        self.m = model
        self.d = mujoco.MjData(model)
        self.side = side
        self.wrist_body = model.body(f"{side}_hand_C_MC").id
        self.kp_bodies = [self.wrist_body] + [model.body(f"{side}_{b}").id for f in FINGERS for b in KEYPOINT_BODIES[f]]
        wj = model.joint(f"{side}_wrist_joint")
        self.wq, self.wv = int(wj.qposadr[0]), int(wj.dofadr[0])
        self.fjoints = [model.joint(i) for i in range(model.njnt)
                        if model.joint(i).name.startswith(side + "_") and model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
        self.fq = np.array([int(j.qposadr[0]) for j in self.fjoints])
        self.fv = np.array([int(j.dofadr[0]) for j in self.fjoints])
        self.frange = np.array([model.jnt_range[j.id] for j in self.fjoints])
        self.dofs = np.concatenate([np.arange(self.wv, self.wv + 6), self.fv])
        self.names = [j.name for j in self.fjoints]
        self.pad3d = True
        self.tip_bodies = [model.body(f"{side}_{f}_fingertip").id for f in FINGERS]
        hb = set(self.kp_bodies)
        def under(b):
            while b:
                if b == self.wrist_body:
                    return True
                b = model.body_parentid[b]
            return False
        self.hand_geoms = [g for g in range(model.ngeom) if model.geom_contype[g] and under(model.geom_bodyid[g])]
        self.distal_geoms = [[g for g in self.hand_geoms if model.geom_bodyid[g] in
                              (model.body(f"{side}_{f}_DP").id, model.body(f"{side}_{f}_fingertip").id,
                               model.body(f"{side}_{f}_elastomer").id)] for f in FINGERS]
        self.table_geoms = [model.geom("table").id]
        self.pad_geoms = [model.geom(f"{side}_{f}_elastomer").id for f in FINGERS]
        ob = model.body("object_target").id
        self.obj_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == ob and model.geom_contype[g]]

    def keypoints(self, qpos):
        self.d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.kp_bodies].copy()

    def contact_rows(self, contacts, depth, wc):
        """Rows pushing selected finger pads `depth` into the object (object pose already in self.d)."""
        m, d = self.m, self.d
        rows, vals = [], []
        jacp = np.zeros((3, m.nv))
        fromto = np.zeros(6)
        for f, on in enumerate(contacts):
            if on <= 0:
                continue
            g1 = self.pad_geoms[f]
            best = None
            for g2 in self.obj_geoms:
                dist = mujoco.mj_geomDistance(m, d, g1, g2, 0.05, fromto)
                if dist < 0.05 and (best is None or dist < best[0]):
                    best = (dist, fromto.copy())
            if best is None:
                continue
            dist, ft = best
            v = ft[3:] - ft[:3]
            nv = np.linalg.norm(v)
            if nv < 1e-6:
                continue
            n = v / nv if dist > 0 else -v / nv
            mujoco.mj_jac(m, d, jacp, None, ft[:3], m.geom_bodyid[g1])
            w = np.sqrt(wc * on)
            rows.append(w * (n @ jacp[:, self.dofs]))
            vals.append(w * (dist + depth))
        return rows, vals

    def squeeze_rows(self, contacts, human_pads, depth, wc):
        """Rows pushing each contacting robot pad point `depth` past the human pad point, toward the centroid
        of this hand's contacting human pads (a closing/squeezing motion that pinches the object)."""
        m, d = self.m, self.d
        on = np.asarray(contacts) > 0.05
        if on.sum() < 2 or not on[0]:
            return [], []
        c = (human_pads[on] * contacts[on, None]).sum(0) / contacts[on].sum()
        rows, vals = [], []
        jacp = np.zeros((3, m.nv))
        for f in np.flatnonzero(on):
            n = c - human_pads[f]
            if np.linalg.norm(n) < 0.01:
                continue
            n /= np.linalg.norm(n)
            b = self.tip_bodies[f]
            pt = d.xpos[b] + d.xmat[b].reshape(3, 3) @ PAD_POINTS[FINGERS[f]]
            mujoco.mj_jac(m, d, jacp, None, pt, b)
            w = np.sqrt(wc * contacts[f])
            if self.pad3d:
                rows.extend(list(w * jacp[:, self.dofs]))
                vals.extend(list(w * (human_pads[f] + depth * contacts[f] * n - pt)))
            else:
                rows.append(w * (n @ jacp[:, self.dofs]))
                vals.append(w * (n @ (human_pads[f] + depth * contacts[f] * n - pt)))
        return rows, vals

    def collision_rows(self, contacts, margin, wcol):
        """Soft non-penetration rows: hand links vs reference object (pads in contact exempt) and the table."""
        m, d = self.m, self.d
        rows, vals = [], []
        jacp = np.zeros((3, m.nv))
        ft = np.zeros(6)
        exempt = set()
        if contacts is not None:
            on = np.asarray(contacts) > 0.05
            if on[0] and on.sum() >= 2:   # only while an opposing squeeze is active
                exempt = {g for f in range(5) if on[f] for g in self.distal_geoms[f]}
        for g in self.hand_geoms:
            for o in self.obj_geoms + self.table_geoms:
                if o in self.obj_geoms and g in exempt:
                    continue
                dist = mujoco.mj_geomDistance(m, d, g, o, margin + 0.01, ft)
                if dist >= margin:
                    continue
                v = ft[3:] - ft[:3]
                nv = np.linalg.norm(v)
                if nv < 1e-7:
                    continue
                n = v / nv if dist > 0 else -v / nv   # from hand point into the obstacle
                mujoco.mj_jac(m, d, jacp, None, ft[:3], m.geom_bodyid[g])
                rows.append(wcol * (-n @ jacp[:, self.dofs]))
                vals.append(wcol * (margin - dist))
        return rows, vals

    def solve(self, qpos, target, weights, q_prev=None, iters=30, reg=1e-3, prior=None, prior_w=0.0,
              contacts=None, depth=0.0, wc=0.0, human_pads=None, margin=0.0, wcol=0.0):
        """Fit keypoints of this hand to target (21,3). qpos is the full model qpos (modified copy returned)."""
        m, d = self.m, self.d
        q = qpos.copy()
        jacp = np.zeros((3, m.nv))
        w = np.sqrt(np.repeat(weights, 3))
        for it in range(iters):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            res = (target - d.xpos[self.kp_bodies]).reshape(-1)
            J = np.zeros((63, len(self.dofs)))
            for k, b in enumerate(self.kp_bodies):
                mujoco.mj_jacBody(m, d, jacp, None, b)
                J[3 * k:3 * k + 3] = jacp[:, self.dofs]
            A = J * w[:, None]
            r = res * w
            if contacts is not None and wc > 0:
                rows, vals = (self.contact_rows(contacts, depth, wc) if human_pads is None
                              else self.squeeze_rows(contacts, human_pads, depth, wc))
                if rows:
                    A = np.vstack([A, np.array(rows)])
                    r = np.concatenate([r, np.array(vals)])
            H = A.T @ A + reg * np.eye(len(self.dofs))
            g = A.T @ r
            if prior is not None and prior_w > 0:
                # pull fingers toward prior configuration
                pf = np.zeros(len(self.dofs))
                pf[6:] = prior - q[self.fq]
                H[6:, 6:] += prior_w * np.eye(len(self.fq))
                g += prior_w * pf
            if wcol > 0:
                rows, vals = self.collision_rows(contacts, margin, wcol)
                if rows:
                    A2 = np.array(rows)
                    H = H + A2.T @ A2
                    g = g + A2.T @ np.array(vals)
            dq = np.linalg.solve(H, g)
            full = np.zeros(m.nv)
            full[self.dofs] = dq
            mujoco.mj_integratePos(m, q, full, 1.0)
            q[self.fq] = np.clip(q[self.fq], self.frange[:, 0], self.frange[:, 1])
            if np.abs(dq).max() < 1e-6:
                break
        return q

    def wrist_pose(self, q):
        return q[self.wq:self.wq + 7].copy()


def human_contacts(task, side, model, dist=0.015, smooth=7):
    """(T,5) in [0,1]: human fingertip near the reference object surface (collision-mesh vertices), smoothed."""
    ob = model.body("object_target").id
    pts = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == ob and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = model.geom_dataid[g]
            v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
            pts.append(R.from_quat(model.geom_quat[g], scalar_first=True).apply(v) + model.geom_pos[g])
    pts = np.concatenate(pts)
    p, q = task.demo.part_pose(task.demo.part_order[0])
    kp = human_keypoints(task, side)[:, TIP_IDX]
    out = np.zeros((len(p), 5))
    for t in range(len(p)):
        W = R.from_quat(q[t], scalar_first=True).apply(pts) + p[t]
        out[t] = np.linalg.norm(kp[t][:, None] - W[None], axis=-1).min(1) < dist
    if smooth > 1:
        k = np.ones(smooth) / smooth
        h = smooth // 2
        out = np.stack([np.convolve(np.pad(out[:, i], h, mode="edge"), k, "valid") for i in range(5)], 1)
    return out


def retarget(task, model, sides=None, iters=40, depth=0.0, wc=0.0, contact_dist=0.015, smooth=7, ramp_s=0.0, mode="squeeze", margin=0.0, wcol=0.0, pad3d=True):
    """Return dict side -> (wrist (T,7), fingers (T,22), names) and the fitted keypoint errors."""
    sides = sides or task.hand_sides
    T = len(task.demo.time_s)
    out = {}
    for side in sides:
        ik = HandIK(model, side)
        ik.pad3d = pad3d
        target = human_keypoints(task, side)
        pos, quat = mano_wrist_pose(task, side)
        q = np.zeros(model.nq)
        q[ik.wq:ik.wq + 3] = pos[0]
        q[ik.wq + 3:ik.wq + 7] = quat[0]
        wts = np.ones(21)
        wts[TIP_IDX] = 3.0
        wts[0] = 2.0
        C = human_contacts(task, side, model, contact_dist, smooth) if wc > 0 else None
        op, oq = task.demo.part_pose(task.demo.part_order[0])
        oadr = int(model.joint("object_target_free").qposadr[0])
        HP = np.asarray(task.demo.hands[side].vertices_m)[:, MANO_PAD_VERTICES] if mode == "squeeze" else None
        W = np.zeros((T, 7)); F = np.zeros((T, len(ik.fq))); err = np.zeros((T, 2))
        for t in range(T):
            if t > 0:
                # warm start; reset wrist position to the human wrist to avoid drift
                q[ik.wq:ik.wq + 3] += pos[t] - pos[t - 1]
                dr = R.from_quat(quat[t], scalar_first=True) * R.from_quat(quat[t - 1], scalar_first=True).inv()
                q[ik.wq + 3:ik.wq + 7] = (dr * R.from_quat(q[ik.wq + 3:ik.wq + 7], scalar_first=True)).as_quat(scalar_first=True)
            q[oadr:oadr + 3] = op[t]; q[oadr + 3:oadr + 7] = oq[t]
            q = ik.solve(q, target[t], wts, iters=iters if t == 0 else 15,
                         contacts=None if C is None else C[t], wc=wc,
                         human_pads=None if HP is None else HP[t], margin=margin,
                         wcol=wcol if np.linalg.norm(q[ik.wq:ik.wq + 3] - op[t]) < 0.3 else 0.0,
                         depth=depth * (min(1.0, t / 30.0 / ramp_s) if ramp_s > 0 else 1.0))
            W[t] = ik.wrist_pose(q)
            F[t] = q[ik.fq]
            kp = ik.keypoints(q)
            e = np.linalg.norm(kp - target[t], axis=1)
            err[t] = e.mean(), e[TIP_IDX].mean()
        out[side] = {"wrist": W, "fingers": F, "names": ik.names, "err": err, "contacts": C}
    return out
