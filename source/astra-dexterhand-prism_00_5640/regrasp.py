"""Optimize the settling phase of a roll before committing the next grasp."""

import argparse
from pathlib import Path

import h2r_io
import numpy as np
from optimize import Planner


def settle(task, prior: Path, out: Path, start: int, end: int, examples):
    n = 40
    planner = Planner(task, n, 104)
    planner.plan(out, prior, start, start)
    planner.action[: 2 * end] = np.load(prior)["actions"][: 2 * end]
    b = planner.b
    rng = np.random.default_rng(1213)
    z = np.zeros((n, 4, 18))
    donor = np.load(examples)["actions"][2 * start : 2 * end, :, :]
    donors = rng.integers(0, 5, n)
    donors[0] = 4
    donor[:, 4] = planner.action[start * 2 : end * 2, 0]
    offsets = donor[:, :, 7:] - donor[:, 4:5, 7:]
    blend = np.ones(n)
    state = planner.states[start, b.ids]
    best = np.inf
    for gen in range(85):
        scale_axes = np.array([0.7] * 6 + [3.8] * 12)
        u = planner.candidates(start, end - start, z * scale_axes)
        u[:, :, 7:] += offsets[:, donors] * blend[None, :, None]
        v, points, _ = b.rollout(state, planner.action[2 * start - 1], u, start)
        cost, err, rel = planner.cost(start, v, points)
        excess = np.maximum(0, (err / [44, 29.85, 39.9, 29.9]).max(axis=(0, 2)) - 1)
        residual = np.linalg.norm(rel[-4:].mean(0) / [8, 6, 6], axis=1)
        loss = 0.25 * cost + residual * 8 + excess * 250 + np.mean(z * z, axis=(1, 2))
        good = excess == 0
        if good.any():
            j = np.argmin(np.where(good, loss, np.inf))
            if loss[j] < best:
                best = loss[j]
                print(
                    gen, round(best, 2), err[:, j].max(0).round(2), rel[-1, j].round(2)
                )
                action = planner.action.copy()
                action[start * 2 : end * 2, 0] = u[:, j]
                np.savez(out, initial=planner.init, actions=action, end=end)
        elite = loss.argsort()[:7]
        idx = elite[rng.integers(7, size=n)]
        idx[0] = elite[0]
        donors = donors[idx]
        donors[-10:] = rng.integers(0, 5, 10)
        blend = blend[idx]
        blend[1:] += rng.normal(0, 0.11, n - 1)
        scale = rng.uniform(0.05, 0.48, (n, 1, 1)) * max(0.17, 1 - gen / 60)
        z = z[idx]
        z[1:] += rng.normal(size=z[1:].shape) * scale[1:]
        z[-10:] = rng.normal(0, 0.3, size=z[-10:].shape)
        blend[-10:] = rng.uniform(0.2, 1.1, 10)
        if best < 12:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task")
    p.add_argument("prior", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("examples")
    args = p.parse_args()
    settle(h2r_io.load_task(args.task), args.prior, args.out, 274, 294, args.examples)
