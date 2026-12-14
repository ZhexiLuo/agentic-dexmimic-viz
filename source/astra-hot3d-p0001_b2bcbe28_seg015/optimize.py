"""Fit a single shared grip on nominal and perturbed MuJoCo rollouts."""

import argparse
from pathlib import Path

import baseline
import h2r_io
import numpy as np
import simulation as sim
from plan import Hand, R, interp, pickup, plan, quat, rotation, sample, wrist

N = 55
pivot = np.array([0.068, 0.002, -0.045])


def desired(pose, delta, n=N):
    fr = np.arange(n + 4)
    a = interp(
        fr,
        [0, 7, 13, 20, 30, 46, 55],
        np.array(
            [
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 0, -1, 0],
                [0, 0, -13, 6],
                [0, 0, -22, 10],
                [0, 0, -22, 10],
                [0, 0, -22, 10],
            ]
        )
        + delta,
    )
    r = rotation(q[: len(fr)])
    u = R.from_rotvec(np.radians(a[:, :3]))
    pp = p[: len(fr)] + r.apply(
        pivot
        + u.apply(pose[:3] - pivot)
        + np.column_stack([a[:, 3], a[:, 3] * 0, a[:, 3] * 0]) * 0.001
    )
    rt = r * u * rotation(pose[3:7])
    return sample(np.column_stack([pp, quat(rt), np.tile(pose[7:], (len(fr), 1))]))[: 10 * n]


def build(a):
    x = first.copy()
    u = original[: 10 * N].copy()
    po = pose.copy()
    po[:3] += a[:3] * 0.001
    po[7:] = (po[7:] + a[3:25]).clip(hand.lo, hand.hi)
    x[0] = np.r_[p[0] + rot[0] @ po[:3], quat(rotation(q[0]) * rotation(po[3:7])), po[7:]]
    bias = np.zeros((7, 4))
    bias[3:] = a[42:50].reshape(2, 4)[[0, 1, 1, 1]]
    y = desired(po, bias)
    u[:, 0, :7] = wrist(y)
    ut = po[7:] + pre
    ut[:17] += a[25:42]
    u[:, 0, 7:] = po[7:] + np.clip(np.arange(len(u))[:, None] / 16, 0, 1) * (ut - po[7:])
    return x, u


scale = np.r_[[1.7] * 3, [0.013] * 17, [0.08] * 5, [0.07] * 17, [3, 4, 4, 3] * 2]


def score(a):
    x, u = build(a)
    b = sim.simulate(x, u)
    return (
        costs(b, N) + 0.03 * np.mean((a / scale) ** 2) + 0.1 * np.mean(np.maximum(0, 4 - b[:, 10]))
    )


def costs(a, n):
    dist = np.linalg.norm(a[:, :3], axis=1)
    ang = np.linalg.norm(a[:, 3:6], axis=1)
    loss = (dist / 40) ** 2 + (ang / 29) ** 2 + (a[:, 6] / 39) ** 4 + (a[:, 8] / 29) ** 4
    return (sum(np.minimum(loss, 20)) + 20 * (n - len(loss))) / n + np.max(
        np.minimum(loss, 12)
    ) * 0.3


def opt(fn, x0, sigma, name, niter=45, pop=24, workers=12):
    import multiprocessing as mp
    import time

    import cma

    cfg = {
        "popsize": pop,
        "verb_log": 0,
        "verbose": -9,
        "seed": 165,
        "CMA_stds": sigma,
        "maxiter": niter,
    }
    es = cma.CMAEvolutionStrategy(x0, 1, cfg)
    start = time.time()
    best = 1e9
    with mp.get_context("fork").Pool(workers) as pool:
        while not es.stop():
            xs = es.ask()
            vals = pool.map(fn, xs, chunksize=1)
            es.tell(xs, vals)
            if min(vals) < best:
                best = min(vals)
                np.save(name, xs[np.argmin(vals)])
            print(
                es.countiter,
                round(time.time() - start, 2),
                round(best, 4),
                round(np.median(vals), 3),
                round(es.sigma, 3),
                flush=True,
            )
    return es.best.x


def assess(b):
    ang = np.linalg.norm(b[:, 3:6], axis=1)
    dist = np.linalg.norm(b[:, :3], axis=1)
    a = costs(b, N) + 0.006 * np.mean(abs(b[20:, 10] - 17))
    bound = np.max([ang.max() / 24, dist.max() / 33, b[:, 6].max() / 37, b[:, 8].max() / 27])
    return (
        a
        + 1.8 * min(3, max(0, bound - 0.9))
        + 0.75 * np.mean((dist[-6:] / 18) ** 2 + (ang[-6:] / 12) ** 2)
    )


def robust(a):
    x, u = build(a)
    vals = []
    for k in (2, 0, 4, 1, 3):
        b = sim.simulate(x, u, env=envs[k])
        v = assess(b)
        if v > 3.2:
            return 3.2 + min(v, 20) * 0.2 - 0.03 * len(vals)
        vals.append(v)
    return 0.55 * np.mean(vals) + 0.45 * max(vals) + 0.03 * np.mean(((a - start) / scale) ** 2)


def main():
    global hand, pose, pre, first, original, start, envs, p, q, rot
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    task = h2r_io.load_task(args.task)
    sim.configure(task)
    p, q, rot = sim.p, sim.q, sim.rot
    hand = Hand(sim.m, 0)
    local = (sim.world[:, 0] - p[:, None]) @ rot
    pose, pre = pickup(hand, local)
    first, _, original = baseline.plan(task)
    envs = [sim.scenario(args.run, task, i) for i in range(5)]
    if args.check:
        start = np.load(Path(__file__).with_name("nominal.npy"))
        grip = np.load(Path(__file__).with_name("grip.npy"))
        print("Nominal and ensemble losses", score(start), robust(grip))
    else:
        start = opt(score, np.zeros(len(scale)), scale, args.output / "nominal.npy", 90, 24, 16)
        grip = opt(robust, start, scale * 0.22, args.output / "grip.npy", 28, 16, 10)
    x, u = plan(task, grip)
    for e in envs:
        b = sim.simulate(x, u, env=e, clip=True)
        print("Local simulation frames and peak hand errors (mm)", len(b), b[:, 6:10].max(0))


if __name__ == "__main__":
    main()
