"""Keypoint IK retargeting: fit wrist pose + 22 finger joints per hand to the 21 MANO keypoints in world space.

The residual matches the benchmark correspondence: wrist measurement frame origin (hand_C_MC) + 20 body origins
(thumb..pinky, base to tip) against MANO-21 reordered wrist, thumb, index, middle, ring, pinky.
"""
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
FINGERS = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
FINGER_JOINTS = ["thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP",
                 "index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP",
                 "middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP",
                 "ring_MCP_FE", "ring_MCP_AA", "ring_PIP", "ring_DIP",
                 "pinky_CMC", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP"]
TIP_ROWS = [4, 8, 12, 16, 20]


class HandModel:
    def __init__(self, model, side):
        self.m = model
        self.d = mujoco.MjData(model)
        self.side = side
        self.wrist_body = model.body(f"{side}_hand_C_MC").id
        self.kp_bodies = [model.body(f"{side}_{b}").id for f in FINGERS.values() for b in f]
        self.jnt = [model.joint(f"{side}_{j}").id for j in FINGER_JOINTS]
        self.qadr = np.array([model.jnt_qposadr[j] for j in self.jnt])
        self.lo = np.array([model.jnt_range[j][0] for j in self.jnt])
        self.hi = np.array([model.jnt_range[j][1] for j in self.jnt])
        fj = model.joint(f"{side}_wrist_joint").id
        self.wadr = model.jnt_qposadr[fj]

    def fk(self, x):
        """x = [pos(3), rotvec(3), q(22)] -> (21,3) keypoints."""
        d = self.d
        d.qpos[self.wadr:self.wadr + 3] = x[:3]
        d.qpos[self.wadr + 3:self.wadr + 7] = R.from_rotvec(x[3:6]).as_quat(scalar_first=True)
        d.qpos[self.qadr] = x[6:]
        mujoco.mj_kinematics(self.m, d)
        out = np.empty((21, 3))
        out[0] = d.xpos[self.wrist_body]
        out[1:] = d.xpos[self.kp_bodies]
        return out


def human_keypoints(joints_m):
    return np.asarray(joints_m)[:, MANO_KEYPOINT_INDICES]


def retarget_hand(model, side, target, w_tip=2.0, w_smooth=0.3, w_wrist=3.0, init=None):
    """target (T,21,3) -> X (T,28) per-frame solution, warm started from the previous frame."""
    hm = HandModel(model, side)
    T = len(target)
    weights = np.ones(21)
    weights[TIP_ROWS] = w_tip
    weights[0] = w_wrist
    lo = np.concatenate([np.full(6, -np.inf), hm.lo])
    hi = np.concatenate([np.full(6, np.inf), hm.hi])
    X = np.zeros((T, 28))
    if init is None:
        x = np.zeros(28)
        x[:3] = target[0, 0]
        # coarse orientation search for the first frame
        best = None
        for rv in R.random(200, random_state=0).as_rotvec():
            x[3:6] = rv
            e = np.linalg.norm(hm.fk(x) - target[0], axis=1).mean()
            if best is None or e < best[0]:
                best = (e, rv.copy())
        x[3:6] = best[1]
        x[6:] = np.clip(0.2, hm.lo, hm.hi)
    else:
        x = init.copy()
    prev = None
    for t in range(T):
        tg = target[t]

        def res(z):
            r = ((hm.fk(z) - tg) * weights[:, None]).ravel()
            if prev is not None:
                s = np.concatenate([(z[:3] - prev[:3]) * 1.0, (z[3:6] - prev[3:6]) * 0.05, (z[6:] - prev[6:]) * 0.02])
                return np.concatenate([r, s * w_smooth])
            return r
        x = np.clip(x, lo + 1e-9, hi - 1e-9)
        sol = least_squares(res, x, bounds=(lo, hi), method="trf", max_nfev=60 if t else 400, xtol=1e-7, ftol=1e-9)
        x = sol.x
        # keep rotvec continuous
        X[t] = x
        prev = x.copy()
    return X


def errors(model, side, X, target):
    hm = HandModel(model, side)
    kp = np.stack([hm.fk(x) for x in X])
    d = np.linalg.norm(kp - target, axis=-1)
    return d.mean(1), d[:, TIP_ROWS].mean(1)


class FastIK:
    """Damped Gauss-Newton on qpos (free wrist + fingers) with analytic MuJoCo Jacobians."""

    def __init__(self, model, side):
        self.hm = HandModel(model, side)
        m = model
        fj = m.joint(f"{side}_wrist_joint").id
        self.vadr_w = m.jnt_dofadr[fj]
        self.vadr_f = np.array([m.jnt_dofadr[j] for j in self.hm.jnt])
        self.cols = np.concatenate([np.arange(self.vadr_w, self.vadr_w + 6), self.vadr_f])
        self.jacp = np.zeros((3, m.nv))

    def set(self, qw, qf):
        d = self.hm.d
        d.qpos[self.hm.wadr:self.hm.wadr + 7] = qw
        d.qpos[self.hm.qadr] = qf

    def kp_jac(self):
        m, d, hm = self.hm.m, self.hm.d, self.hm
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        bodies = [hm.wrist_body] + hm.kp_bodies
        P = np.empty((21, 3))
        J = np.empty((63, len(self.cols)))
        for k, b in enumerate(bodies):
            P[k] = d.xpos[b]
            mujoco.mj_jac(m, d, self.jacp, None, d.xpos[b], b)
            J[3 * k:3 * k + 3] = self.jacp[:, self.cols]
        return P, J

    def solve(self, tg, qw, qf, weights, prev=None, w_prev=None, iters=30, lam=1e-4, zmin=None, w_floor=10.0):
        m, d = self.hm.m, self.hm.d
        W = np.repeat(weights, 3)
        for _ in range(iters):
            self.set(qw, qf)
            P, J = self.kp_jac()
            r = ((tg - P) * weights[:, None]).ravel()
            Jw = J * W[:, None]
            H = Jw.T @ Jw
            g = Jw.T @ r
            if zmin is not None:
                # table clearance barrier: keypoints (joint centres) stay a finger radius above the table top
                low = np.flatnonzero(P[:, 2] < zmin)
                if len(low):
                    Jz = J[3 * low + 2] * w_floor
                    H = H + Jz.T @ Jz
                    g = g + Jz.T @ ((zmin - P[low, 2]) * w_floor)
            if prev is not None:
                dq = np.zeros(28)
                dq[:3] = prev[0][:3] - qw[:3]
                dq[3:6] = (R.from_quat(qw[3:], scalar_first=True).inv()
                           * R.from_quat(prev[0][3:], scalar_first=True)).as_rotvec()
                dq[6:] = prev[1] - qf
                H = H + np.diag(w_prev)
                g = g + w_prev * dq
            A = H + lam * np.eye(28)
            step = np.linalg.solve(A, g)
            # active set: finger joints at a bound whose step points outward are frozen, then re-solve
            for _k in range(3):
                at_lo = (qf <= self.hm.lo + 1e-6) & (step[6:] < 0)
                at_hi = (qf >= self.hm.hi - 1e-6) & (step[6:] > 0)
                act = np.flatnonzero(at_lo | at_hi) + 6
                if not len(act):
                    break
                free = np.setdiff1d(np.arange(28), act)
                step = np.zeros(28)
                step[free] = np.linalg.solve(A[np.ix_(free, free)], g[free])
            qpos = d.qpos.copy()
            dv = np.zeros(m.nv)
            dv[self.cols] = step
            mujoco.mj_integratePos(m, qpos, dv, 1.0)
            qw = qpos[self.hm.wadr:self.hm.wadr + 7].copy()
            qf = np.clip(qpos[self.hm.qadr], self.hm.lo, self.hm.hi)
            if np.abs(step).max() < 1e-6:
                break
        return qw, qf


def retarget_hand_fast(model, side, target, w_tip=2.0, w_wrist=3.0, w_prev=None, init=None, zmin=None):
    """Same objective as retarget_hand, solved with analytic Jacobians; init=(T,28) warm start for frame 0."""
    ik = FastIK(model, side)
    hm = ik.hm
    T = len(target)
    weights = np.ones(21)
    weights[TIP_ROWS] = w_tip
    weights[0] = w_wrist
    if w_prev is None:
        w_prev = np.concatenate([np.full(3, 1e-3), np.full(3, 1e-4), np.full(22, 1e-4)])
    if init is None:
        best = None
        qf0 = np.clip(0.2, hm.lo, hm.hi)
        for rq in R.random(300, random_state=0).as_quat(scalar_first=True):
            x = np.concatenate([target[0, 0], R.from_quat(rq, scalar_first=True).as_rotvec(), qf0])
            e = np.linalg.norm(hm.fk(x) - target[0], axis=1).mean()
            if best is None or e < best[0]:
                best = (e, rq)
        qw = np.concatenate([target[0, 0], best[1]])
        qf = qf0.copy()
    else:
        qw = np.concatenate([init[0, :3], R.from_rotvec(init[0, 3:6]).as_quat(scalar_first=True)])
        qf = init[0, 6:].copy()
    qw, qf = ik.solve(target[0], qw, qf, weights, iters=300, zmin=zmin)
    X = np.zeros((T, 28))
    prev = None
    for t in range(T):
        qw, qf = ik.solve(target[t], qw, qf, weights, prev=prev, w_prev=w_prev if prev else None, iters=40, zmin=zmin)
        prev = (qw.copy(), qf.copy())
        X[t, :3] = qw[:3]
        X[t, 3:6] = R.from_quat(qw[3:], scalar_first=True).as_rotvec()
        X[t, 6:] = qf
    for t in range(1, T):
        r = X[t, 3:6]
        ang = np.linalg.norm(r)
        if ang > 1e-9:
            alt = r / ang * (ang - 2 * np.pi)
            if np.linalg.norm(alt - X[t - 1, 3:6]) < np.linalg.norm(r - X[t - 1, 3:6]):
                X[t, 3:6] = alt
    return X
