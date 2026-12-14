"""Grasp refinement with a small ensemble of perturbed contact models."""

import argparse
import copy
import multiprocessing as mp
from pathlib import Path

import mujoco as mj
import numpy as np
import optimize as op
from plan import offset, rotation


def init(task: Path, directory: Path) -> np.ndarray:
    global conditions
    op.setup(task)
    default = op.m
    x = op.base
    for file in sorted(directory.glob("0[1-6]-*.npz")):
        with np.load(file) as z:
            x = offset(x, z["frames"], z["param"], op.r)
    conditions = [(default, 2)]
    for friction, mass, lag, com in [
        (0.82, 1.08, 4, 0.003),
        (1.16, 0.94, 1, -0.004),
        (0.92, 1.02, 2, -0.005),
    ]:
        m = copy.copy(default)
        m.body_mass[1:3] *= mass
        m.body_inertia[1:3] *= mass
        m.body_ipos[1] += [com, -com, -com]
        m.geom_friction[:, 0] *= friction
        mj.mj_setConst(m, op.d)
        conditions.append((m, lag))
    return x


def get_model(i):
    op.m, lag = conditions[i]
    return lag


def cost(param):
    x = offset(basis, frames, param, op.r)
    cmds = op.commands(x)
    scores = []
    for i, state in enumerate(checkpoints):
        lag = get_model(i)
        y, _ = op.rollout(cmds, start, end, state, lag)
        z = op.measure(y, start)
        relative = op.r[start + 1 : end + 1].inv() * rotation(y[:, 3:7])
        center = [0.052, 0.080, 0.032]
        drift = np.linalg.norm(
            y[:, :3]
            - op.p[start + 1 : end + 1]
            + op.r[start + 1 : end + 1].apply(relative.apply(center) - center),
            axis=1,
        )
        e = np.c_[z, drift] / [30, 15, 22, 33, 33, 24, 24, 0.021]
        penalty = (np.minimum(e, 4) ** 2) * [0.3, 0.75, 0.45, 0.13, 0.13, 0.45, 0.45, 1]
        loss = (
            penalty.mean(0).sum()
            + penalty[-4:].mean(0).sum() * 0.4
            + np.maximum(e - 1, 0).max(0).sum() * 0.4
        )
        scores.append(loss)
    return np.mean(scores) + max(scores) * 0.7 + 0.055 * np.mean((param / 10) ** 2)


def tune(x, name, knots, iters, sigma, models=3, count=30):
    global frames, basis, start, end, checkpoints
    frames = np.array(knots)
    basis = x
    start = frames[0] - 6
    end = frames[-1] - 4
    checkpoints = []
    for i in range(models):
        lag = get_model(i)
        checkpoints.append(
            op.rollout(op.commands(x), 0, start, op.start_state(), lag)[1]
        )
    mu = np.zeros((len(knots), 2, 11))
    scale = np.ones_like(mu) * sigma
    scale[:, :, [3, 5, 8]] *= 1.8
    scale[[0, -1]] = 0
    winner = mu.copy()
    best = np.inf
    rng = np.random.default_rng(117 + start)
    with mp.get_context("fork").Pool(8) as pool:
        for k in range(iters):
            params = mu + scale * rng.normal(size=(count, *mu.shape))
            params[0] = mu
            params[1 : count // 3] = winner + (params[1 : count // 3] - mu) * 0.35
            scores = pool.map(cost, params, chunksize=1)
            order = np.argsort(scores)
            if scores[order[0]] < best:
                best = scores[order[0]]
                winner = params[order[0]].copy()
                np.savez(name, frames=frames, param=winner)
                print(name, k, round(best, 3))
            good = np.concatenate([params[order[: count // 6]], winner[None]])
            mu = good.mean(0)
            scale = 0.8 * scale + 0.2 * good.std(0)
    return offset(x, frames, winner, op.r)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    x = init(args.task, args.output)
    x = tune(x, args.output / "11-grasp", [78, 84, 89, 94, 99, 104, 110, 116], 18, 5, 4)
    x = tune(
        x,
        args.output / "12-support",
        [97, 104, 111, 116, 121, 126, 131, 136, 141],
        22,
        6,
        4,
    )
    tune(
        x,
        args.output / "13-regrip",
        [115, 120, 125, 129, 133, 139, 145, 151, 158],
        24,
        6,
        4,
    )


if __name__ == "__main__":
    main()
