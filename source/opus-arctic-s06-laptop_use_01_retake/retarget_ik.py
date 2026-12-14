"""Keypoint IK: fit the Sharpa Wave hands (free wrist + 22 finger joints each) to the 21 benchmark hand keypoints.

The keypoints are exactly the bodies used by the benchmark hand-tracking metric (wrist measurement frame + 4 bodies per
finger, conf/evaluation/hands/sharpa_wave/keypoints.yaml), so the IK objective is the scoring objective. The human
reference keypoints are rebuilt from the demo MANO joints with the metric spec's correspondence (mano_indices).
Damped least squares with MuJoCo body Jacobians on the task's own scene model, warm-started frame to frame.
"""

import numpy as np
import mujoco

MANO_INDICES = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
FINGER_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
FINGERTIPS = [4, 8, 12, 16, 20]


def keypoint_bodies(side):
    names = [f"{side}_hand_C_MC"]
    for finger in ("thumb", "index", "middle", "ring", "pinky"):
        names += [f"{side}_{b}" for b in FINGER_BODIES[finger]]
    return names


def human_keypoints(demo, side):
    """(T, 21, 3) human reference keypoints in benchmark order."""
    return np.asarray(demo.hands[side].joints_m)[:, MANO_INDICES]


class HandIK:
    def __init__(self, model, side):
        self.m = model
        self.d = mujoco.MjData(model)
        self.side = side
        self.bodies = [model.body(n).id for n in keypoint_bodies(side)]
        wj = model.joint(f"{side}_wrist_joint")
        self.wrist_qadr = wj.qposadr[0]
        self.wrist_dadr = wj.dofadr[0]
        self.fingers = [j for j in range(model.njnt)
                        if model.joint(j).name.startswith(side + "_") and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        self.f_qadr = np.array([model.jnt_qposadr[j] for j in self.fingers])
        self.f_dadr = np.array([model.jnt_dofadr[j] for j in self.fingers])
        self.f_lo = model.jnt_range[self.fingers, 0]
        self.f_hi = model.jnt_range[self.fingers, 1]
        self.dofs = np.concatenate([np.arange(self.wrist_dadr, self.wrist_dadr + 6), self.f_dadr])
        self.w = np.ones(21)
        self.w[0] = 1.0
        self.w[FINGERTIPS] = 5.0
        self.jacp = np.zeros((3, model.nv))

    def finger_names(self):
        return [self.m.joint(j).name for j in self.fingers]

    def set_q(self, wrist7, fingers):
        self.d.qpos[self.wrist_qadr:self.wrist_qadr + 7] = wrist7
        self.d.qpos[self.f_qadr] = fingers

    def get_q(self):
        return self.d.qpos[self.wrist_qadr:self.wrist_qadr + 7].copy(), self.d.qpos[self.f_qadr].copy()

    def fk(self):
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.bodies].copy()

    def solve(self, target, iters=20, damping=1e-4, reg_prev=None, reg_w=0.0):
        """target (21,3). Returns final keypoints error per point."""
        m, d = self.m, self.d
        n = len(self.dofs)
        for _ in range(iters):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            p = d.xpos[self.bodies]
            err = (target - p) * self.w[:, None]
            J = np.zeros((63, n))
            for k, b in enumerate(self.bodies):
                mujoco.mj_jacBody(m, d, self.jacp, None, b)
                J[3 * k:3 * k + 3] = self.jacp[:, self.dofs] * self.w[k]
            e = err.reshape(-1)
            H = J.T @ J + damping * np.eye(n)
            g = J.T @ e
            if reg_prev is not None and reg_w > 0:
                # pull fingers towards previous frame solution (temporal smoothness)
                cur = d.qpos[self.f_qadr]
                H[6:, 6:] += reg_w * np.eye(n - 6)
                g[6:] += reg_w * (reg_prev - cur)
            dq = np.linalg.solve(H, g)
            step = np.max(np.abs(dq))
            if step > 0.2:
                dq *= 0.2 / step
            v = np.zeros(m.nv)
            v[self.dofs] = dq
            mujoco.mj_integratePos(m, d.qpos, v, 1.0)
            d.qpos[self.f_qadr] = np.clip(d.qpos[self.f_qadr], self.f_lo, self.f_hi)
            if step < 1e-5:
                break
        return np.linalg.norm(target - self.fk(), axis=1)


def initial_guess(ik, target):
    """Wrist position at the reference wrist, orientation from a palm frame; fingers slightly flexed."""
    wrist7 = np.zeros(7)
    wrist7[3] = 1.0
    fingers = np.clip(np.full(len(ik.fingers), 0.1), ik.f_lo, ik.f_hi)
    ik.set_q(wrist7, fingers)
    # Offset carriage so that the wrist keypoint lands at the target wrist
    p = ik.fk()[0]
    wrist7[:3] = target[0] - p
    ik.set_q(wrist7, fingers)
    # Try a coarse set of orientations and keep the best after a short solve
    best = None
    rng = np.random.default_rng(0)
    for trial in range(48):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        w7 = wrist7.copy()
        w7[3:] = q
        ik.set_q(w7, fingers)
        p0 = ik.fk()[0]
        w7[:3] += target[0] - p0
        ik.set_q(w7, fingers)
        e = ik.solve(target, iters=40)
        score = (e * ik.w).sum()
        if best is None or score < best[0]:
            best = (score, ik.get_q())
    ik.set_q(*best[1])
    return best[1]


def _score(e):
    """Normalised version of the success criterion: worst of mean keypoint / 4 cm and mean fingertip / 3 cm."""
    return max(e.mean() / 0.04, e[FINGERTIPS].mean() / 0.03)


def multistart(ik, target, wrist_seed, rng, n=40, iters=60):
    best = None
    for k in range(n):
        w7 = wrist_seed.copy()
        q = rng.normal(size=4)
        w7[3:] = q / np.linalg.norm(q)
        fing = rng.uniform(ik.f_lo, ik.f_hi) * 0.6
        ik.set_q(w7, fing)
        w7[:3] += target[0] - ik.fk()[0]
        ik.set_q(w7, fing)
        e = ik.solve(target, iters=iters)
        if best is None or _score(e) < best[0]:
            best = (_score(e), ik.get_q(), e)
    return best


def solve_sequence(model, demo, side, log=print, restart_score=0.7, seed=0):
    """Return wrist (T,7) carriage free-joint poses, fingers (T,22), keypoint errors (T,21).

    Warm-started DLS per frame; when the warm solution's normalised error exceeds `restart_score`, random restarts
    are tried and the better basin is kept (and then warm-started from).
    """
    ik = HandIK(model, side)
    rng = np.random.default_rng(seed)
    target = human_keypoints(demo, side)
    T = len(target)
    W = np.zeros((T, 7))
    F = np.zeros((T, len(ik.fingers)))
    E = np.zeros((T, 21))
    best = multistart(ik, target[0], np.array([0, 0, 0, 1, 0, 0, 0.0]), rng, n=60)
    ik.set_q(*best[1])
    restarts = 0
    for t in range(T):
        prev = ik.get_q()
        e = ik.solve(target[t], iters=60 if t == 0 else 25, reg_prev=prev[1], reg_w=1e-4)
        if _score(e) > restart_score:
            warm = (_score(e), ik.get_q(), e)
            cand = multistart(ik, target[t], prev[0], rng, n=30)
            restarts += 1
            if cand[0] < warm[0] - 0.05:
                ik.set_q(*cand[1])
                e = cand[2]
            else:
                ik.set_q(*warm[1])
                e = warm[2]
        W[t], F[t] = ik.get_q()
        E[t] = e
        if t % 100 == 0:
            log(f"[ik {side}] t={t} mean kp err {E[t].mean()*100:.2f} cm tip {E[t][FINGERTIPS].mean()*100:.2f} cm restarts {restarts}")
    return W, F, E, ik.finger_names()
