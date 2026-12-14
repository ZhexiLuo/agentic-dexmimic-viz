"""Offline direct search over low-dimensional wrist and finger splines."""

import argparse
import copy
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from plan import Plan, R, quat, rot

from surrogate import World


def adjust(u, start, end, values):
    v = u.copy()
    amp = np.asarray(values).reshape(-1, 2, 9)
    # Keep the entry boundary fixed even with a one-tick command lead.
    frame = np.arange(start * 10 + 2, min(end * 10, len(v)))
    phase = (frame - start * 10 - 1) / ((end - start) * 10 - 1) * (len(amp) + 1)
    basis = np.maximum(0.0, 1.0 - np.abs(phase[:, None] - np.arange(1, len(amp) + 1)))
    b = np.einsum("tk,ksj->tsj", basis, amp)
    v[frame, :, :3] += 0.034 * b[:, :, :3]
    v[frame, :, 3:7] = quat(
        R.from_rotvec(0.14 * b[:, :, 3:6].reshape(-1, 3)) * rot(v[frame, :, 3:7].reshape(-1, 4))
    ).reshape(-1, 2, 4)
    v[frame, :, 7:12] += b[:, :, 6:7] * [0.038, 0.035, 0.04, 0.03, 0.04]
    for i in (12, 16, 20, 25):
        v[frame, :, i : i + 4] += b[:, :, 7:8] * [0.035, 0, 0.12, 0.06]
        v[frame, :, i + 1] += b[:, :, 8] * 0.026
    return v


def loss(a):
    pos = np.linalg.norm(a[:, :3], axis=1)
    ang = np.linalg.norm(a[:, 3:6], axis=1)
    if mode == "coarse":
        obj = np.sqrt((pos / 46) ** 2 + (ang / 32) ** 2)
    else:
        obj = np.maximum(np.sqrt((pos / 48) ** 2 + (ang / 48) ** 2), ang / 29)
    metrics = np.c_[obj, a[:, 6:8] / 40, a[:, 8:10] / 30]
    high = np.max(metrics, axis=1)
    result = (
        (4 if mode == "focus" else 1) * high.max()
        + 0.5 * high.mean()
        + 0.5 * np.mean(high[-6:])
        + 0.35 * np.mean(obj)
    )
    if mode == "coarse":
        result += 2 * np.maximum(0, high - 0.87).mean()
    else:
        scale, margin = (6, 0.86) if mode == "focus" else (4, 0.89)
        result += scale * np.maximum(0, high - margin).mean()
        result += 0.4 * np.mean(obj[-4:])
    return result, np.round([pos.max(), ang.max(), *a[:, 6:10].max(0), pos[-1], ang[-1]], 1)


def simulate(job):
    index, values = job
    w = worlds[index]
    w.d = copy.copy(states[index])
    w.i = start * 10
    arr = w.run(x, adjust(u, start, stop, values), end)
    return loss(arr)


def optimize(pool, count, knots, seed):
    rng = np.random.default_rng(seed)
    center = np.zeros(18 * knots)
    sigma, decay = {"coarse": (0.83, 0.91), "tune": (0.65, 0.947), "focus": (0.36, 0.934)}[mode]
    best = np.inf
    # Fit one common correction per interval against all five simulated domains.
    previous = center.copy()
    for gen in range(count):
        pop = rng.normal(size=(12, center.size)) * sigma + center
        pop[0] = previous
        pop[1] = center
        records = pool.map(simulate, [(i, v) for v in pop for i in range(5)], chunksize=1)
        scores = np.array([r[0] for r in records]).reshape(-1, 5)
        mean_weight, max_weight = (0.5, 0.5) if mode == "coarse" else (0.42, 0.58)
        cost = mean_weight * scores.mean(1) + max_weight * scores.max(1) + 0.018 * np.mean(pop**2, axis=1)
        order = cost.argsort()
        ix = order[0]
        if cost[ix] < best:
            best = cost[ix]
            previous = pop[ix].copy()
            details = np.stack([r[1] for r in records[ix * 5 : ix * 5 + 5]])
            print(gen, round(best, 3), scores[ix].round(2), details.max(0), flush=True)
            save_solution(previous)
        center = pop[order[:4]].T @ np.array([0.42, 0.28, 0.19, 0.11])
        sigma *= decay


def save_solution(values):
    result = history + [[start, stop, values.tolist()]]
    dest.with_suffix(".tmp").write_text(json.dumps(result))
    dest.with_suffix(".tmp").replace(dest)


def apply(u, history):
    for start, stop, values in history:
        u = adjust(u, start, stop, values)
    return u


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", type=Path)
    parser.add_argument("rollout", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("previous")
    parser.add_argument("dest", type=Path)
    parser.add_argument("start", type=int)
    parser.add_argument("stop", type=int)
    parser.add_argument("end", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("knots", type=int)
    parser.add_argument("mode", choices=["coarse", "tune", "focus"])
    args = parser.parse_args()
    mode = args.mode
    p = Plan(args.task)
    f = np.load(args.base)
    history = json.loads(Path(args.previous).read_text()) if args.previous != "-" else []
    x, u = f["x"], apply(f["u"], history)
    start, stop, end, dest = args.start, args.stop, args.end, args.dest
    worlds = [World(p, args.rollout, i) for i in range(5)]
    for w in worlds:
        w.start(x)
        w.run(x, u, start)
    states = [w.d for w in worlds]
    with Pool(6) as pool:
        optimize(pool, args.count, args.knots, start)
