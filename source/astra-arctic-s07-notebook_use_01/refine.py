import argparse
from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np

from plan import build
from search import Preview


def cost(y: np.ndarray, end: int) -> float:
    distances = np.linalg.norm(y[:, 4:7], axis=1)
    angles = np.linalg.norm(y[:, 7:10], axis=1)
    hinge = abs(y[:, 10])
    hand = np.maximum(y[:, :4] - [34, 34, 25, 25], 0)
    score = distances + angles * 1.25 + hinge * .85
    score += 2 * np.maximum(distances - 33, 0) + 3 * np.maximum(angles - 19, 0)
    score += 4 * hand.sum(1)
    return (np.minimum(220, score).sum() + 220 * (end - 24 - len(y))) / (end - 24) + hand.max() * 1.6


def refine(task, initial: np.ndarray, output: Path) -> None:
    base = build(task)
    nominal = Preview(task, base)
    varied = Preview(task, base)
    m = varied.model
    m.body_mass[1:3] *= 1.06
    m.body_inertia[1:3] *= 1.06
    m.geom_friction[:, 0] *= .85
    mj.mj_setConst(m, mj.MjData(m))
    rng = np.random.default_rng(924)
    mean = initial.copy()
    mean[2] -= 5
    mean[22] += 6
    scale = np.repeat([.42, .66, 1, 1], 10) * np.tile([4, 4, 5, 4, 4, 5, 7, 7, 7, 7], 4)
    best = initial
    for it in range(18):
        end = min(103, 80 + it * 2)
        pop = mean + rng.normal(size=(15, len(mean))) * scale * .945 ** it
        pop[0], pop[1] = mean, best
        score = np.array([cost(nominal.rollout(x, end), end) for x in pop])
        ids = score.argsort()[:6]
        other = np.array([cost(varied.rollout(pop[j], end), end) for j in ids])
        combined = np.maximum(score[ids], other) + .4 * (score[ids] + other)
        elite = pop[ids[combined.argsort()[:4]]]
        mean = np.average(elite, axis=0, weights=[4, 3, 2, 1])
        best = elite[0]
        np.save(output, best)
        print(it, end, combined.min(), score.min(), other.min(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    refine(h2r_io.load_task(args.task), np.load(Path(__file__).with_name("lift.npy")), args.output)
