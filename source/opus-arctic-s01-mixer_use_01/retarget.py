"""Keypoint IK retargeting of the MANO-21 reference onto the Sharpa Wave free-wrist hands.

For every reference frame and hand, a damped Gauss-Newton solve over the wrist free joint (6 dof) and the 22
finger joints minimises the weighted distance between the 21 robot keypoints (wrist measurement frame origin and
the finger body origins used by the benchmark correspondence) and the human MANO-21 keypoints, with a soft prior on
the wrist orientation from the MANO global rotation and a temporal smoothness prior (warm start + damping).
"""

import numpy as np
import mujoco

# MANO stores wrist, index, middle, pinky, ring, thumb joints, then five tips -> wrist, thumb..pinky order.
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
FINGER_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
MANO_AXES_IN_WRIST = {
    "right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
    "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float),
}
TIP_INDICES = [4, 8, 12, 16, 20]


def quat_to_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def mat_to_quat(m):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(m, float).reshape(9))
    return q


def human_keypoints(arrays, side):
    return np.asarray(arrays[f"{side}_joints_m"])[:, MANO_KEYPOINT_INDICES]


def human_wrist_rotation(arrays, side):
    """World rotation of the robot wrist measurement frame implied by the MANO global rotation."""
    quats = np.asarray(arrays[f"{side}_mano_quat"])[:, 0]
    C = MANO_AXES_IN_WRIST[side]
    return np.stack([quat_to_mat(q) @ C.T for q in quats])


class HandIK:
    def __init__(self, model, side, joint_names):
        self.m = model
        self.d = mujoco.MjData(model)
        self.side = side
        self.wrist_joint = model.joint(f"{side}_wrist_joint")
        self.wrist_body = model.body(f"{side}_hand_C_MC").id
        self.qadr = int(self.wrist_joint.qposadr[0])
        self.vadr = int(self.wrist_joint.dofadr[0])
        self.fingers = [n for n in joint_names if n.startswith(side + "_") and n != f"{side}_wrist_joint"]
        self.fq = np.array([model.joint(n).qposadr[0] for n in self.fingers])
        self.fv = np.array([model.joint(n).dofadr[0] for n in self.fingers])
        self.lo = model.jnt_range[[model.joint(n).id for n in self.fingers], 0]
        self.hi = model.jnt_range[[model.joint(n).id for n in self.fingers], 1]
        self.bodies = [self.wrist_body] + [model.body(f"{side}_{b}").id for f in FINGER_BODIES for b in FINGER_BODIES[f]]
        self.dofs = np.concatenate([np.arange(self.vadr, self.vadr + 6), self.fv])
        w = np.ones(21)
        w[0] = 1.0
        w[TIP_INDICES] = 60.0
        self.w = w

    def keypoints(self, qpos):
        self.d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.bodies].copy()

    def solve(self, qpos, target, wrist_rot, iters=40, rot_weight=0.0005, damping=1e-4, prior=None, prior_w=0.0):
        """qpos: full model qpos (warm start, modified copy returned). target: (21,3)."""
        m, d = self.m, self.d
        q = qpos.copy()
        jacp = np.zeros((3, m.nv))
        nd = len(self.dofs)
        for _ in range(iters):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rows, res = [], []
            for k, b in enumerate(self.bodies):
                mujoco.mj_jac(m, d, jacp, None, d.xpos[b], b)
                sw = np.sqrt(self.w[k])
                rows.append(sw * jacp[:, self.dofs])
                res.append(sw * (target[k] - d.xpos[b]))
            # wrist orientation prior (world-frame rotation error)
            R = d.xmat[self.wrist_body].reshape(3, 3)
            E = wrist_rot @ R.T
            err = np.zeros(3)
            mujoco.mju_quat2Vel(err, mat_to_quat(E), 1.0)
            jr = np.zeros((3, m.nv))
            mujoco.mj_jacBody(m, d, None, jr, self.wrist_body)
            rows.append(np.sqrt(rot_weight) * jr[:, self.dofs])
            res.append(np.sqrt(rot_weight) * err)
            if prior is not None and prior_w > 0:
                Jp = np.zeros((len(self.fq), nd))
                Jp[np.arange(len(self.fq)), 6 + np.arange(len(self.fq))] = np.sqrt(prior_w)
                rows.append(Jp)
                res.append(np.sqrt(prior_w) * (prior - q[self.fq]))
            J = np.vstack(rows)
            r = np.concatenate(res)
            dq = np.linalg.solve(J.T @ J + damping * np.eye(nd), J.T @ r)
            full = np.zeros(m.nv)
            full[self.dofs] = dq
            mujoco.mj_integratePos(m, q, full, 1.0)
            q[self.fq] = np.clip(q[self.fq], self.lo, self.hi)
            if np.linalg.norm(dq) < 1e-6:
                break
        return q


def retarget(model, joint_names, arrays, sides, iters_first=200, iters=30):
    """Return dict side -> (wrist_pos (T,3), wrist_quat (T,4), finger_q (T,22)) and keypoint errors."""
    out = {}
    for side in sides:
        ik = HandIK(model, side, joint_names)
        target = human_keypoints(arrays, side)
        rots = human_wrist_rotation(arrays, side)
        T = len(target)
        q = model.qpos0.copy()
        q[ik.qadr:ik.qadr + 3] = target[0, 0]
        q[ik.qadr + 3:ik.qadr + 7] = mat_to_quat(rots[0])
        q[ik.fq] = np.clip(0.2, ik.lo, ik.hi)
        wp, wq, fq, err, tip = [], [], [], [], []
        for t in range(T):
            q = ik.solve(q, target[t], rots[t], iters=iters_first if t == 0 else iters)
            kp = ik.keypoints(q)
            dist = np.linalg.norm(kp - target[t], axis=1)
            err.append(dist.mean())
            tip.append(dist[TIP_INDICES].mean())
            wp.append(q[ik.qadr:ik.qadr + 3].copy())
            wq.append(q[ik.qadr + 3:ik.qadr + 7] / np.linalg.norm(q[ik.qadr + 3:ik.qadr + 7]))
            fq.append(q[ik.fq].copy())
        out[side] = dict(wrist_pos=np.array(wp), wrist_quat=np.array(wq), fingers=np.array(fq),
                         finger_names=ik.fingers, kp_err=np.array(err), tip_err=np.array(tip))
    return out


# ---------------------------------------------------------------------------------------------------------------
# Bounded least-squares IK with object penetration avoidance (used for the final plan).
from scipy.optimize import least_squares  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402


class ObjectAwareIK(HandIK):
    """least_squares over [wrist dpos, wrist drotvec, fingers] with keypoint, tip and penetration residuals."""

    def __init__(self, model, side, joint_names, tip_w=15.0, pen_w=30.0, pen_allow=0.002):
        super().__init__(model, side, joint_names)
        self.w = np.ones(21)
        self.w[TIP_INDICES] = tip_w
        self.pen_w, self.pen_allow = pen_w, pen_allow
        hand_bodies = {b for b in range(model.nbody) if model.body(b).name.startswith(side + "_")}
        self.hand_geoms = {g for g in range(model.ngeom) if model.geom_bodyid[g] in hand_bodies}
        self.obj_geoms = {g for g in range(model.ngeom) if model.body(model.geom_bodyid[g]).name.startswith("object")}
        self.npen = 12

    def set_object(self, qpos_obj_slice, values):
        self.obj_q = (qpos_obj_slice, values)

    def _q(self, base, x):
        q = base.copy()
        q[self.qadr:self.qadr + 3] = base[self.qadr:self.qadr + 3] + x[:3]
        R = Rotation.from_rotvec(x[3:6]).as_matrix() @ quat_to_mat(base[self.qadr + 3:self.qadr + 7])
        q[self.qadr + 3:self.qadr + 7] = mat_to_quat(R)
        q[self.fq] = x[6:]
        return q

    def residual(self, x, base, target, wrist_rot, rot_w, use_pen):
        q = self._q(base, x)
        d, m = self.d, self.m
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        kp = d.xpos[self.bodies]
        r = [(np.sqrt(self.w)[:, None] * (kp - target)).ravel()]
        R = d.xmat[self.wrist_body].reshape(3, 3)
        r.append(np.sqrt(rot_w) * Rotation.from_matrix(wrist_rot @ R.T).as_rotvec())
        pen = np.zeros(self.npen)
        if use_pen:
            mujoco.mj_collision(m, d)
            depths = []
            for c in d.contact[:d.ncon]:
                g1, g2 = c.geom1, c.geom2
                if (g1 in self.hand_geoms and g2 in self.obj_geoms) or (g2 in self.hand_geoms and g1 in self.obj_geoms):
                    depths.append(max(0.0, -c.dist - self.pen_allow))
            depths = sorted(depths, reverse=True)[:self.npen]
            pen[:len(depths)] = depths
        r.append(self.pen_w * pen)
        return np.concatenate(r)

    def solve_ls(self, base, target, wrist_rot, x0=None, rot_w=0.0005, use_pen=True, max_nfev=60):
        if x0 is None:
            x0 = np.concatenate([np.zeros(6), base[self.fq]])
        lo = np.concatenate([-np.full(3, 0.2), -np.full(3, 3.0), self.lo])
        hi = np.concatenate([np.full(3, 0.2), np.full(3, 3.0), self.hi])
        x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
        sol = least_squares(self.residual, x0, bounds=(lo, hi), args=(base, target, wrist_rot, rot_w, use_pen),
                            max_nfev=max_nfev, diff_step=1e-4, x_scale="jac")
        return self._q(base, sol.x)


def object_qpos(model, demo, t):
    pos, quat = demo.part_pose("bottom")
    a = model.joint("object_bottom_free").qposadr[0]
    h = model.joint("object_hinge").qposadr[0]
    return [(slice(a, a + 3), pos[t]), (slice(a + 3, a + 7), quat[t]), (h, demo.arrays["joint_hinge_rad"][t])]


def score(dd):
    return max(dd[TIP_INDICES].mean() / 0.03, dd.mean() / 0.04)


def retarget_ls(model, joint_names, demo, sides, tip_w=15.0, pen_w=30.0, starts=16, seed=0, log=print):
    """Frame-by-frame warm-started bounded LS IK; multi-start on the first frame and on frames scoring > 0.95."""
    rng = np.random.default_rng(seed)
    arrays = demo.arrays
    out = {}
    for side in sides:
        ik = ObjectAwareIK(model, side, joint_names, tip_w=tip_w, pen_w=pen_w)
        target = human_keypoints(arrays, side)
        rots = human_wrist_rotation(arrays, side)
        T = len(target)
        q = model.qpos0.copy()
        wp, wq, fq, err, tip = [], [], [], [], []
        for t in range(T):
            for sl, v in object_qpos(model, demo, t):
                q[sl] = v
            cands = []
            if t == 0:
                inits = []
                for r in range(starts):
                    b = q.copy()
                    b[ik.qadr:ik.qadr + 3] = target[t, 0] + (rng.normal(0, 0.02, 3) if r else 0)
                    R = rots[t] if r == 0 else Rotation.from_rotvec(rng.normal(0, 0.4, 3)).as_matrix() @ rots[t]
                    b[ik.qadr + 3:ik.qadr + 7] = mat_to_quat(R)
                    b[ik.fq] = np.clip(0.3, ik.lo, ik.hi) if r == 0 else rng.uniform(ik.lo, ik.hi)
                    inits.append(b)
            else:
                inits = [q.copy()]
            for b in inits:
                qq = ik.solve_ls(b, target[t], rots[t], max_nfev=200 if t == 0 else 40)
                dd = np.linalg.norm(ik.keypoints(qq) - target[t], axis=1)
                cands.append((score(dd), qq, dd))
            if cands[0][0] > 0.95 and t > 0:
                # local restart: re-solve from the human-wrist-aligned pose with previous fingers
                b = q.copy()
                b[ik.qadr:ik.qadr + 3] = target[t, 0]
                b[ik.qadr + 3:ik.qadr + 7] = mat_to_quat(rots[t])
                qq = ik.solve_ls(b, target[t], rots[t], max_nfev=120)
                dd = np.linalg.norm(ik.keypoints(qq) - target[t], axis=1)
                cands.append((score(dd), qq, dd))
            s, q, dd = min(cands, key=lambda c: c[0])
            err.append(dd.mean())
            tip.append(dd[TIP_INDICES].mean())
            wp.append(q[ik.qadr:ik.qadr + 3].copy())
            wq.append(q[ik.qadr + 3:ik.qadr + 7] / np.linalg.norm(q[ik.qadr + 3:ik.qadr + 7]))
            fq.append(q[ik.fq].copy())
            if t % 100 == 0:
                log(f"{side} t={t} score={s:.3f} kp={dd.mean():.4f} tip={dd[TIP_INDICES].mean():.4f}")
        out[side] = dict(wrist_pos=np.array(wp), wrist_quat=np.array(wq), fingers=np.array(fq),
                         finger_names=ik.fingers, kp_err=np.array(err), tip_err=np.array(tip))
    return out
