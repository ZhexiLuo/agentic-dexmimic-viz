"""Contact-depth squeeze with a hard hand-fidelity budget.

For each frame and participating hand: find, by coordinate search over per-finger curl scalars, finger targets that
push the contacting links a few mm into the object (so the position servos generate grip force), while keeping the
benchmark hand-keypoint and fingertip errors inside a strict budget (below the 4 cm / 3 cm success limits). Only
finger joints move; the wrist stays at the keypoint-IK solution.
"""

import numpy as np

from grasp import FINGERS
from retarget import TIP_IDX


def solve(opt, side, ik, p, q, hk, *, depth=-0.003, kp_budget=0.034, tip_budget=0.024, band=0.012,
          steps=(0.35, 0.18, 0.09, 0.045, 0.02), sweeps=4):
    nf = len(opt.names)
    dirs = opt.dirs
    w = np.array([2.0] + [1.0] * 20)
    w[[4, 8, 12, 16, 20]] = 1.6
    pos = ik["pos"]
    quat = ik["quat"]
    base = np.asarray(ik["fingers"], float)
    oq = opt.oq

    def score(t, x):
        opt.d.qpos[oq:oq + 3] = p[t]
        opt.d.qpos[oq + 3:oq + 7] = q[t]
        opt._kin(pos[t], quat[t], np.clip(x, opt.lo, opt.hi))
        kp = np.linalg.norm(opt.keypoints() - hk[t], axis=1)
        over = max(0.0, kp.mean() - kp_budget) + max(0.0, kp[TIP_IDX].mean() - tip_budget)
        c = opt.contacts(band)
        cost = 300.0 * over
        for f in FINGERS:
            dist, pt, n = c[f]
            if pt is None and dist >= band:
                continue
            cost += abs(dist - depth) + 0.02 * max(0.0, dist)
        return cost, kp.mean(), kp[TIP_IDX].mean()

    out = base.copy()
    for t in range(len(base)):
        x = base[t].copy()
        best, kp, tip = score(t, x)
        for _ in range(sweeps):
            improved = False
            for step in steps:
                for f in FINGERS:
                    for sgn in (1, -1):
                        trial = x.copy()
                        trial = np.clip(trial + sgn * step * dirs[f], opt.lo, opt.hi)
                        cost, kp2, tip2 = score(t, trial)
                        if cost < best - 1e-6:
                            best, kp, tip, x, improved = cost, kp2, tip2, trial, True
            if not improved:
                break
        out[t] = x
    return out
