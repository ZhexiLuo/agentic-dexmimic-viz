"""Per-frame keypoint IK for the free-wrist Sharpa Wave hands (MuJoCo kinematics, damped Gauss-Newton).

The robot keypoints are the bench's correspondence: the wrist measurement frame origin followed by four body origins
per finger (thumb, index, middle, ring, pinky; the last one is the fingertip body). The human targets are MANO-21
keypoints reordered to the same semantics. For each frame and hand we solve for the 6-DoF wrist pose (the free joint,
i.e. exactly the pose target sent to the server) and the 22 finger joints, warm-started from the previous frame.
"""
import numpy as np
import mujoco

FINGER_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
TIP_INDICES = [4, 8, 12, 16, 20]


def keypoint_bodies(side):
    names = [f"{side}_hand_C_MC"]
    for finger in ("thumb", "index", "middle", "ring", "pinky"):
        names += [f"{side}_{b}" for b in FINGER_BODIES[finger]]
    return names


class HandIK:
    def __init__(self, model, side, finger_joint_names):
        self.m, self.side = model, side
        self.d = mujoco.MjData(model)
        self.bodies = [model.body(n).id for n in keypoint_bodies(side)]
        free = model.joint(f"{side}_wrist_joint")
        self.qadr, self.dadr = free.qposadr[0], free.dofadr[0]
        self.fj = [model.joint(n) for n in finger_joint_names]
        self.fq = np.array([j.qposadr[0] for j in self.fj])
        self.fd = np.array([j.dofadr[0] for j in self.fj])
        self.lo = np.array([model.jnt_range[j.id][0] for j in self.fj])
        self.hi = np.array([model.jnt_range[j.id][1] for j in self.fj])
        self.dofs = np.r_[np.arange(self.dadr, self.dadr + 6), self.fd]
        w = np.ones(21)
        w[TIP_INDICES] = 4.0
        w[0] = 2.0
        self.w = w

    def fk(self, qpos):
        self.d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.xpos[self.bodies].copy()

    def solve(self, qpos, target, iters=30, damping=1e-4, q_prev=None, smooth=0.0):
        """Return qpos (full model vector) with this hand's wrist + fingers fitted to target (21, 3)."""
        q = qpos.copy()
        jac = np.zeros((3, self.m.nv))
        for _ in range(iters):
            pts = self.fk(q)
            res = (target - pts) * self.w[:, None]
            J = np.zeros((63, len(self.dofs)))
            for k, b in enumerate(self.bodies):
                mujoco.mj_jac(self.m, self.d, jac, None, pts[k], b)
                J[3 * k:3 * k + 3] = jac[:, self.dofs] * self.w[k]
            r = res.ravel()
            H = J.T @ J + damping * np.eye(len(self.dofs))
            g = J.T @ r
            if q_prev is not None and smooth > 0:
                dq_prev = np.zeros(len(self.dofs))
                v = np.zeros(self.m.nv)
                mujoco.mj_differentiatePos(self.m, v, 1.0, q, q_prev)
                dq_prev = v[self.dofs]
                H += smooth * np.eye(len(self.dofs))
                g += smooth * dq_prev
            dx = np.linalg.solve(H, g)
            v = np.zeros(self.m.nv)
            v[self.dofs] = dx
            mujoco.mj_integratePos(self.m, q, v, 1.0)
            q[self.fq] = np.clip(q[self.fq], self.lo, self.hi)
            if np.abs(dx).max() < 1e-6:
                break
        return q

    def wrist_pose(self, q):
        return q[self.qadr:self.qadr + 7].copy()

    def fingers(self, q):
        return q[self.fq].copy()


def solve_sequence(model, sides, finger_names, targets, init_qpos, wrist_quats=None):
    """targets: {side: (T, 21, 3)}; wrist_quats: optional {side: (T, 4)} wrist orientation guesses.
    Returns {side: (wrist (T,7), fingers (T,22))}, per-frame errors (keypoint mean, fingertip mean)."""
    out, errs = {}, {}
    for side in sides:
        ik = HandIK(model, side, finger_names[side])
        T = len(targets[side])
        q = init_qpos.copy()
        # Initialise the wrist at the target wrist keypoint.
        q[ik.qadr:ik.qadr + 3] = targets[side][0, 0]
        W, F, E = np.zeros((T, 7)), np.zeros((T, len(ik.fq))), np.zeros((T, 2))
        def score(qq):
            dist = np.linalg.norm(ik.fk(qq) - targets[side][t], axis=1)
            return (ik.w * dist).sum(), dist

        for t in range(T):
            cands = [ik.solve(q, targets[side][t], iters=200 if t == 0 else 25,
                              q_prev=None if t == 0 else q.copy(), smooth=1e-3)]
            if wrist_quats is not None:
                q2 = q.copy()
                q2[ik.qadr:ik.qadr + 3] = targets[side][t, 0]
                q2[ik.qadr + 3:ik.qadr + 7] = wrist_quats[side][t]
                q2[ik.fq] = np.clip(0.2, ik.lo, ik.hi)
                cands.append(ik.solve(q2, targets[side][t], iters=200 if t == 0 else 60))
            q = min(cands, key=lambda c: score(c)[0])
            dist = score(q)[1]
            E[t] = dist.mean(), dist[TIP_INDICES].mean()
            W[t], F[t] = ik.wrist_pose(q), ik.fingers(q)
        out[side], errs[side] = (W, F), E
    return out, errs


def solve_sequence_lsq(model, sides, finger_names, targets, init_wrist, tip_weight=4.0, smooth=0.05,
                       restart_tip_m=0.012, seed=0):
    """Bounded least-squares keypoint IK per frame (scipy TRF), warm-started and lightly smoothed toward the
    previous frame; frames whose fingertip error stays above restart_tip_m get random finger restarts.
    init_wrist: {side: (T, 7)} wrist pose guesses (position = MANO wrist, orientation from MANO axes)."""
    from scipy.optimize import least_squares
    rng = np.random.default_rng(seed)
    out, errs = {}, {}
    for side in sides:
        ik = HandIK(model, side, finger_names[side])
        tg_all = targets[side]
        T = len(tg_all)
        w = np.ones(21)
        w[TIP_INDICES] = tip_weight
        w[0] = 2.0
        W, F, E = np.zeros((T, 7)), np.zeros((T, len(ik.fq))), np.zeros((T, 2))
        base = model.qpos0.copy()
        prev = None

        def unpack(x, ref):
            qq = ref.copy()
            v = np.zeros(model.nv)
            v[ik.dadr:ik.dadr + 6] = x[:6]
            mujoco.mj_integratePos(model, qq, v, 1.0)
            qq[ik.fq] = x[6:]
            return qq

        for t in range(T):
            tg = tg_all[t]
            ref = base.copy()
            if prev is None:
                ref[ik.qadr:ik.qadr + 7] = init_wrist[side][t]
                fin0 = np.clip(0.3, ik.lo, ik.hi)
            else:
                ref[ik.qadr:ik.qadr + 7] = prev[0]
                fin0 = prev[1]

            def f(x, xp):
                r = ((ik.fk(unpack(x, ref)) - tg) * w[:, None]).ravel()
                if xp is None:
                    return r
                return np.r_[r, smooth * (x - xp)]

            lo = np.r_[-np.full(6, 1.5), ik.lo]
            hi = np.r_[np.full(6, 1.5), ik.hi]
            xp = None if prev is None else np.r_[np.zeros(6), prev[1]]
            starts = [np.r_[np.zeros(6), fin0]]
            if prev is not None:
                g = base.copy()
                g[ik.qadr:ik.qadr + 7] = init_wrist[side][t]
                v = np.zeros(model.nv)
                mujoco.mj_differentiatePos(model, v, 1.0, ref, g)
                starts.append(np.r_[np.clip(v[ik.dadr:ik.dadr + 6], -1.4, 1.4), fin0])
            best = None
            tries = 0
            while True:
                for x0 in starts:
                    sol = least_squares(f, x0, args=(xp,), bounds=(lo, hi), max_nfev=200 if prev is None else 60)
                    d = np.linalg.norm(ik.fk(unpack(sol.x, ref)) - tg, axis=1)
                    key = d.mean() + d[TIP_INDICES].mean()
                    if best is None or key < best[0]:
                        best = (key, sol.x, d)
                if best[2][TIP_INDICES].mean() < restart_tip_m or tries >= (12 if prev is None else 4):
                    break
                tries += 1
                starts = [np.r_[best[1][:6], rng.uniform(ik.lo, ik.hi)]]
            qq = unpack(best[1], ref)
            W[t], F[t] = ik.wrist_pose(qq), ik.fingers(qq)
            E[t] = best[2].mean(), best[2][TIP_INDICES].mean()
            prev = (W[t].copy(), F[t].copy())
        out[side], errs[side] = (W, F), E
    return out, errs
