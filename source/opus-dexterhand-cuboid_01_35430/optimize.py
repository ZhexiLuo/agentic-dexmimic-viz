"""Offline CEM trajectory optimization of plan offsets in the local MuJoCo replica.

Decision variables: offsets on the retargeted plan (wrist position 3, wrist rotation vector 3, 22 finger joints)
at knots every `knot` frames inside a window; linearly interpolated between knots and zero outside.
Cost: per-frame normalized benchmark errors (object surface/orientation, hand keypoint/fingertip), with a
steep penalty above each threshold. Windows are optimized sequentially, the optimized prefix is kept.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from main import Plan, build_targets  # noqa: E402
from controller import Controller  # noqa: E402
from localsim import LocalSim  # noqa: E402
from retarget import KEYPOINT_BODIES, TIPS  # noqa: E402

TICKS = 10  # physics steps per 30 Hz frame / control period
# Robustness scenarios (contact friction scale, object mass scale) bracketing the sim-dr ranges.
SCENARIOS = [(1.0, 1.0)]


class Problem:
    def __init__(self, model_xml, hello, semantics, plan_path, cfg, grid, surface):
        self.sims = [LocalSim(model_xml, semantics, hello, f, m) for f, m in SCENARIOS]
        self.sim = self.sims[0]
        self.hello, self.cfg = hello, cfg
        self.base = Plan(plan_path, cfg)
        g = np.load(grid)
        self.ref = g["poses"][:, 0]
        self.kref = g["hand_left_keypoints_m"]
        self.pts = np.load(surface)["points"][0]
        m = self.sim.m
        self.wrist = m.body("left_hand_C_MC").id
        self.kpb = [m.body(f"left_{b}").id for b in KEYPOINT_BODIES]
        self.n = len(self.ref)
        self.offsets = np.zeros((self.n, 28))

    def plan_with(self, offsets):
        p = copy.copy(self.base)
        p.pos = self.base.pos + offsets[:, :3]
        p.rots = self.base.rots * R.from_rotvec(offsets[:, 3:6])
        p.fingers = self.base.fingers + offsets[:, 6:]
        return p

    def errors(self, k):
        d = self.sim.d
        op = self.sim.obj_pose()
        ra = R.from_quat(op[3:], scalar_first=True); rr = R.from_quat(self.ref[k, 3:], scalar_first=True)
        ang = np.degrees((ra * rr.inv()).magnitude())
        se = np.linalg.norm(ra.apply(self.pts) + op[:3] - rr.apply(self.pts) - self.ref[k, :3], axis=1).mean()
        kp = np.vstack([d.xpos[self.wrist][None], d.xpos[self.kpb]])
        e = np.linalg.norm(kp - self.kref[k], axis=1)
        return np.array([se / 0.05, ang / 30.0, e.mean() / 0.04, e[TIPS].mean() / 0.03])

    def start(self, offsets):
        plan = self.plan_with(offsets)
        ctrl = Controller(self.hello, plan, self.cfg)
        init = build_targets(self.hello, plan, 0.0)
        self.sim.reset(init, self.ref[0])
        return plan, ctrl

    def run_one(self, offsets, f0, f1, state=None):
        """Simulate frames f0..f1; returns (cost, per-frame normalized errors, saved state at f0)."""
        plan = self.plan_with(offsets)
        if state is None:
            plan, ctrl = self.start(offsets)
            f = 0
        else:
            simstate, cstate = state
            mujoco.mj_setState(self.sim.m, self.sim.d, simstate, mujoco.mjtState.mjSTATE_INTEGRATION)
            ctrl = Controller(self.hello, plan, self.cfg)
            ctrl.corr_p, ctrl.corr_r = cstate[0].copy(), cstate[1].copy()
            f = f0
        errs = []
        saved = None
        while f < f1:
            if f == f0 and saved is None:
                st = np.zeros(mujoco.mj_stateSize(self.sim.m, mujoco.mjtState.mjSTATE_INTEGRATION))
                mujoco.mj_getState(self.sim.m, self.sim.d, st, mujoco.mjtState.mjSTATE_INTEGRATION)
                saved = (st, (ctrl.corr_p.copy(), ctrl.corr_r.copy()))
            fr = self.sim.frame()
            t_before = self.sim.d.time
            self.sim.apply(ctrl.step(fr, TICKS * self.sim.dt))
            self.sim.step(TICKS)
            f += 1
            if self.sim.d.time < t_before or not np.isfinite(self.sim.d.qpos).all():
                # MuJoCo auto-reset after a divergence: treat as a total failure of the remaining frames.
                n_left = max(f1 - max(f, f0) + 1, 1)
                errs = list(errs) + [np.full(4, 4.0)] * n_left
                break
            if f >= f0:
                errs.append(self.errors(min(f, self.n - 1)))
        errs = np.minimum(np.array(errs), 4.0)
        cost = (errs ** 2).sum() + 2000.0 * (np.maximum(errs - 0.85, 0) ** 2).sum()
        return cost, errs, saved

    def run(self, offsets, f0, f1, state=None):
        """Mean cost over scenarios; errs is the elementwise worst case; state is a list per scenario."""
        costs, errs, saved = [], [], []
        for k, sim in enumerate(self.sims):
            self.sim = sim
            c, e, st = self.run_one(offsets, f0, f1, None if state is None else state[k])
            costs.append(c); errs.append(e); saved.append(st)
        self.sim = self.sims[0]
        return float(np.mean(costs)), np.max(errs, axis=0), saved


def knots_to_offsets(base, x, f0, f1, knot):
    ks = np.arange(f0, f1 + 1, knot)
    off = base.copy()
    xs = x.reshape(len(ks), 28).copy()
    xs[0] = 0.0  # continuity with the prefix
    frames = np.arange(f0, min(f1 + knot, len(base)))
    for j in range(28):
        off[frames, j] = base[frames, j] + np.interp(frames, np.r_[ks, ks[-1] + knot], np.r_[xs[:, j], 0.0])
    return off


def cem(prob, f0, f1, knot, iters, pop, elite, sigma, seed=0):
    rng = np.random.default_rng(seed)
    ks = np.arange(f0, f1 + 1, knot)
    dim = len(ks) * 28
    scale = np.tile(np.r_[[0.01] * 3, [0.08] * 3, [0.15] * 22], len(ks)) * sigma
    mu = np.zeros(dim); sd = scale.copy()
    _, _, state = prob.run(prob.offsets, f0, f0 + 1)
    best_x, best_c = mu.copy(), prob.run(prob.offsets, f0, min(f1 + 2 * knot, prob.n - 1), state)[0]
    print(f"window {f0}-{f1}: initial cost {best_c:.1f}", flush=True)
    for it in range(iters):
        xs = mu + sd * rng.standard_normal((pop, dim))
        xs[0] = best_x
        costs = np.array([prob.run(knots_to_offsets(prob.offsets, x, f0, f1, knot), f0, min(f1 + 2 * knot, prob.n - 1), state)[0] for x in xs])
        order = np.argsort(costs)
        if costs[order[0]] < best_c:
            best_c, best_x = costs[order[0]], xs[order[0]].copy()
        el = xs[order[:elite]]
        mu = 0.7 * el.mean(0) + 0.3 * mu
        sd = np.maximum(0.7 * el.std(0) + 0.3 * sd * 0.8, scale * 0.05)
        print(f"  it {it} best {best_c:.1f} gen-min {costs[order[0]]:.1f} median {np.median(costs):.1f}", flush=True)
    prob.offsets = knots_to_offsets(prob.offsets, best_x, f0, f1, knot)
    return best_c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="runtime.xml of an evaluation run of this task")
    ap.add_argument("--hello", required=True, help="hello message (json) of the evaluation server")
    ap.add_argument("--semantics", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows", default="15:105")
    ap.add_argument("--knot", type=int, default=6)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--pop", type=int, default=24)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--init_offsets", default=None)
    a = ap.parse_args()
    hello = json.loads(Path(a.hello).read_text())
    sem = json.loads(Path(a.semantics).read_text())
    cfg = json.loads(Path(a.config).read_text())
    prob = Problem(a.model, hello, sem, a.plan, cfg, Path(a.spec) / "grid_reference.npz",
                   Path(a.spec) / "surface_points.npz")
    if a.init_offsets:
        prob.offsets = np.load(a.init_offsets)
    t = time.time()
    c, errs, _ = prob.run(prob.offsets, 0, prob.n)
    print(f"full baseline cost {c:.1f}, frames over threshold {(errs.max(1) > 1).sum()}, first {np.argmax(errs.max(1) > 1)}, {time.time()-t:.1f}s", flush=True)
    for w in a.windows.split(","):
        f0, f1 = map(int, w.split(":"))
        cem(prob, f0, f1, a.knot, a.iters, a.pop, max(4, a.pop // 6), a.sigma)
        np.save(a.out + ".offsets.npy", prob.offsets)
        c, errs, _ = prob.run(prob.offsets, 0, prob.n)
        bad = errs.max(1) > 1
        print(f"after window {w}: full cost {c:.1f}, frames over {bad.sum()}, first {np.argmax(bad) if bad.any() else None}", flush=True)
    p = prob.plan_with(prob.offsets)
    z = dict(np.load(a.plan, allow_pickle=True))
    z["wrist_pos"] = p.pos
    z["wrist_quat"] = p.rots.as_quat(scalar_first=True)
    z["fingers"] = p.fingers
    np.savez(a.out, **z)


if __name__ == "__main__":
    main()
