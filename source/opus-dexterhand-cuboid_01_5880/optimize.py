"""Sequential sampling-based (CEM) optimisation of feed-forward corrections in the local physics replica.

The horizon is cut into windows of W reference frames. For each window, a 13-D knot (wrist offset: 3 translation +
3 rotation about the reference object centre; finger offsets: 5 per-finger flexion deltas + thumb CMC/MCP
abduction) is optimised by the cross-entropy method; the correction is linear between consecutive knots. Each
candidate is simulated in closed loop (with the online object correction of controller.py) over the window plus a
look-ahead window, and scored with the benchmark's per-frame limits (object surface/orientation, hand
keypoint/fingertip). The best knot is committed and the simulation advances.

Usage: python optimize.py --task <task_dir> --out optimized_plan.npz [--plan-cache plan.npz]
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

LIM = np.array([0.05, np.radians(30), 0.04, 0.03])
DIM = 13


def finger_basis(names, full=False):
    """(7, 22) map from knot finger params to joint deltas; full=True: identity (one param per joint)."""
    if full:
        return np.eye(len(names))
    B = np.zeros((7, len(names)))
    for j, n in enumerate(names):
        for fi, f in enumerate(["thumb", "index", "middle", "ring", "pinky"]):
            if f"_{f}_" in n and any(k in n for k in ("_FE", "_PIP", "_DIP", "_IP")):
                B[fi, j] = 1.0
        if "thumb_CMC_AA" in n:
            B[5, j] = 1.0
        if "thumb_MCP_AA" in n:
            B[6, j] = 1.0
    return B


def cost_of(E, n_main):
    r = np.minimum(E / LIM, 3.0)
    w = np.ones(len(E))
    w[n_main:] = 0.5
    over = np.maximum(r - 0.8, 0)
    return float((w * ((r ** 2).sum(1) + 200 * (over ** 2).sum(1) + 1000 * (r > 1).any(1))).sum())


_G = {}


# Robustness variants: (friction scale, object mass scale, observation lag, command lag) in control periods.
VARIANTS = [(1.0, 1.0, 0, 0, (0, 0, 0)), (0.85, 1.05, 2, 1, (0, 0, 0)), (1.15, 0.95, 1, 0, (0, 0, 0)),
            (1.0, 1.08, 1, 1, (0.007, 0, -0.002)), (0.9, 1.0, 1, 0, (-0.007, 0, 0))]


def _init(task_dir, plan_path, cfg, full=False, n_var=1):
    from setup_local import setup
    from evalsim import Evaluator
    from localsim import LocalSim
    z = np.load(plan_path, allow_pickle=True)
    plan = {k: z[k] for k in z.files}
    plan["finger_names"] = list(plan["finger_names"])
    task, cfg, ctl, sim, ev = setup(task_dir, plan, cfg)
    sims, evs = [sim], [ev]
    for fr, ms, ol, al, com in VARIANTS[1:n_var]:
        s2 = LocalSim(task.scene_xml, task.robot.semantics, sim.side, sim.m.body(sim.obj).name)
        s2.perturb(fr, ms, com)
        e2 = Evaluator(task, s2, ctl, cfg)
        e2.park, e2.obs_lag, e2.act_lag = ev.park, ol, al
        s2.m.opt.timestep = sim.m.opt.timestep
        st = sim.get_state()
        s2.set_state(st)
        sims.append(s2)
        evs.append(e2)
    _G.update(task=task, ctl=ctl, sim=sim, ev=ev, sims=sims, evs=evs, B=finger_basis(ctl.finger_names, full))


def get_states():
    return [(s.get_state(), _G["ctl"].off.get(f"v{j}", np.zeros(6)).copy(),
             {k: list(v) for k, v in _G["evs"][j].hist.items()}, {k: list(v) for k, v in _G["evs"][j].cmds.items()})
            for j, s in enumerate(_G["sims"])]


def set_states(states):
    _G["ctl"].off = {}
    for j, (st, off, hist, cmds) in enumerate(states):
        _G["sims"][j].set_state(st)
        _G["ctl"].off[f"v{j}"] = off.copy()
        _G["evs"][j].hist = {k: list(v) for k, v in hist.items()}
        _G["evs"][j].cmds = {k: list(v) for k, v in cmds.items()}


def run_all(f0, f1):
    return [ev.run(f0, f1, ep=f"v{j}") for j, ev in enumerate(_G["evs"])]


def apply_knots(ctl, B, f0, f1, k0, k1, W, n):
    """Write linear correction k0->k1 on frames [f0, f1], then hold k1 until f1 + W."""
    T = len(ctl.t)
    for i in range(f0, min(f1 + W + 1, T)):
        a = min(1.0, (i - f0) / max(f1 - f0, 1))
        k = (1 - a) * k0 + a * k1
        ctl.plan_off[i] = k[:6]
        ctl.finger_delta[i] = k[6:] @ B


def _eval(args):
    states, k0, k1, f0, W, look = args
    ctl, B = _G["ctl"], _G["B"]
    T = len(ctl.t)
    f1 = min(f0 + W, T - 1)
    f2 = min(f1 + look, T - 1)
    pod, fdd = ctl.plan_off.copy(), ctl.finger_delta.copy()
    apply_knots(ctl, B, f0, f1, k0, k1, look, T)
    set_states(states)
    Es = run_all(f0, f2)
    ctl.plan_off[:], ctl.finger_delta[:] = pod, fdd
    costs = [cost_of(E, f1 - f0) for E in Es]
    return float(np.mean(costs) + 0.5 * np.max(costs)), np.max(np.stack(Es), axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--plan-cache", required=True, help="IK plan npz (written by main.py --plan-cache)")
    ap.add_argument("--config", default=str(HERE / "config.json"))
    ap.add_argument("--out", default=str(HERE / "optimized_plan.npz"))
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--look", type=int, default=10)
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variants", type=int, default=1, help="number of robustness variants (1-3)")
    ap.add_argument("--resume", default=None, help="reuse knots of a previous optimised plan")
    ap.add_argument("--resume-frame", type=int, default=0)
    ap.add_argument("--stop-frame", type=int, default=10 ** 9)
    ap.add_argument("--max-backtrack", type=int, default=2)
    ap.add_argument("--full-fingers", action="store_true", help="one knot parameter per finger joint")
    ap.add_argument("--accept", type=float, default=0.9, help="max error/limit ratio accepted without retry")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text()) if Path(args.config).exists() else {}
    cfg = {k: v for k, v in cfg.items() if k != "use_optimized"}
    _init(args.task, args.plan_cache, cfg, args.full_fingers, args.variants)
    global DIM
    DIM = 6 + _G["B"].shape[0]
    ctl, sim, ev, B = _G["ctl"], _G["sim"], _G["ev"], _G["B"]
    T = len(ctl.t)
    rng = np.random.default_rng(args.seed)
    if args.full_fingers:
        sig0 = np.array([0.01] * 3 + [0.12] * 3 + [0.12] * (DIM - 6))
        lo = -np.array([0.03] * 3 + [0.5] * 3 + [0.5] * (DIM - 6))
    else:
        sig0 = np.array([0.01] * 3 + [0.12] * 3 + [0.12] * 5 + [0.1] * 2)
        lo = -np.array([0.03] * 3 + [0.5] * 3 + [0.4] * 5 + [0.3] * 2)
    pool = mp.get_context("fork").Pool(args.workers, initializer=_init, initargs=(args.task, args.plan_cache, cfg, args.full_fingers, args.variants))
    def cem(state, _off, k0, f0, W, look, samples, iters, scale):
        mu, sig = k0.copy(), sig0 * scale
        best = (None, None, None)
        for it in range(iters):
            cands = mu + sig * rng.standard_normal((samples, DIM))
            cands[0] = mu
            if it == 0:
                cands[1] = k0
            cands = np.clip(cands, lo, -lo)
            res = pool.map(_eval, [(state, k0, c, f0, W, look) for c in cands])
            costs = np.array([r[0] for r in res])
            order = np.argsort(costs)
            if best[0] is None or costs[order[0]] < best[0]:
                best = (costs[order[0]], cands[order[0]], res[order[0]][1])
            elite = cands[order[:max(4, samples // 8)]]
            mu, sig = elite.mean(0), np.maximum(elite.std(0), sig0 * 0.15)
        return best

    # stack of committed windows: (f0, f1, state_at_f0, off_at_f0, k0, k1, errors)
    stack = []
    k0 = np.zeros(DIM)
    f0 = 0
    t0 = time.time()
    backtracks = {}
    if args.resume:
        rz = np.load(args.resume, allow_pickle=True)
        for fa, ka, fb, kb in zip(rz["knot_frames"][:-1], rz["knots"][:-1], rz["knot_frames"][1:], rz["knots"][1:]):
            if fb > args.resume_frame:
                break
            state = get_states()
            off = None
            apply_knots(ctl, B, int(fa), int(fb), ka, kb, args.look, T)
            set_states(state)
            E = np.max(np.stack(run_all(int(fa), int(fb))), axis=0)
            stack.append((int(fa), int(fb), state, off, ka.copy(), kb.copy(), E))
            k0, f0 = kb.copy(), int(fb)
        worst = max((w[6].max(0) / LIM).max() for w in stack) if stack else 0
        print(f"resumed to frame {f0}, worst ratio so far {worst:.2f}", flush=True)
    while f0 < min(T - 1, args.stop_frame):
        W = args.window
        f1 = min(f0 + W, T - 1)
        state = get_states()
        off = None
        level = backtracks.get(f0, 0)
        best = cem(state, off, k0, f0, W, args.look * (1 + level), args.samples * (1 + level), args.iters + level,
                   1.0 + 0.5 * level)
        ratio = best[2][:f1 - f0].max(0) / LIM
        if ratio.max() > args.accept and level < args.max_backtrack:
            best2 = cem(state, off, k0, f0, W, args.look * 2, args.samples * 3, args.iters + 2, 2.0)
            if best2[0] < best[0]:
                best = best2
            ratio = best[2][:f1 - f0].max(0) / LIM
        if ratio.max() > args.accept and stack and backtracks.get(stack[-1][0], 0) < args.max_backtrack:
            pf0, pf1, pstate, poff, pk0, pk1, pE = stack.pop()
            backtracks[pf0] = backtracks.get(pf0, 0) + 1
            print(f"  backtrack to {pf0} (level {backtracks[pf0]}), ratio {ratio.max():.2f}", flush=True)
            set_states(pstate)
            k0, f0 = pk0, pf0
            continue
        k1 = best[1]
        apply_knots(ctl, B, f0, f1, k0, k1, args.look, T)
        set_states(state)
        Es = run_all(f0, f1)
        E = Es[0]
        lost = [j for j, Ej in enumerate(Es) if j and (Ej.max(0) / LIM).max() > 1.5]
        if lost:  # re-synchronise variants that lost the object to the nominal state
            st = get_states()
            set_states([st[0] if j in lost else st[j] for j in range(len(st))])
            print(f"  resync variants {lost}", flush=True)
        e = np.max(np.stack(Es), axis=0).max(0) / LIM
        print(f"[{time.time() - t0:6.1f}s] frames {f0}-{f1} cost {best[0]:.1f} worst ratios "
              f"surf {e[0]:.2f} ori {e[1]:.2f} kp {e[2]:.2f} tip {e[3]:.2f}", flush=True)
        stack.append((f0, f1, state, off, k0.copy(), k1.copy(), E))
        k0 = k1
        f0 = f1
    knots = [(0, np.zeros(DIM))] + [(w[1], w[5]) for w in stack]
    if args.resume and f0 < T - 1:  # keep the previous plan's knots after the stop frame
        for fb, kb in zip(rz["knot_frames"], rz["knots"]):
            if fb > f0:
                apply_knots(ctl, B, knots[-1][0], int(fb), knots[-1][1], kb, 0, T)
                knots.append((int(fb), kb))
    allE = [np.zeros(4)] + [e for w in stack for e in w[6]]
    pool.close()
    z = np.load(args.plan_cache, allow_pickle=True)
    out = {k: z[k] for k in z.files}
    out["wrist_off"] = ctl.plan_off.copy()
    out["finger_delta"] = ctl.finger_delta.copy()
    out["knot_frames"] = np.array([k[0] for k in knots])
    out["knots"] = np.array([k[1] for k in knots])
    out["local_errors"] = np.array(allE)
    np.savez(args.out, **out)
    E = np.array(allE)
    ok = (E <= LIM).all(1)
    print("local nominal: frames passing", ok.sum(), "/", len(E), "first fail", np.flatnonzero(~ok)[:1])


if __name__ == "__main__":
    main()
