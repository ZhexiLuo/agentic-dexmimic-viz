"""Optimize a pair of wrist and finger offsets over the set-down phase."""

import argparse
import copy
import multiprocessing as mp
from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from adjust import correct
from ik import MANO, TIPS, keypoints, rot
from plan import controls, left_path, right_path

start = 384
here = Path(__file__).resolve().parent


def roll(state, ctrl):
    delta = np.zeros(3)
    out = []
    for i, u in enumerate(ctrl):
        state.ctrl[:] = u[:, 7:].reshape(-1)
        for k in range(2):
            qi = 14 + 29 * k
            vi = 12 + 28 * k
            mj.mju_subQuat(delta, u[k, 3:7], state.qpos[qi + 3 : qi + 7])
            state.qfrc_applied[vi : vi + 3] = (
                300 * (u[k, :3] - state.qpos[qi : qi + 3])
                - 62.42 * state.qvel[vi : vi + 3]
            )
            state.qfrc_applied[vi + 3 : vi + 6] = (
                20 * delta - 4.07 * state.qvel[vi + 3 : vi + 6]
            )
        mj.mj_step(m, state)
        if i % 10 == 9:
            out.append(np.r_[state.qpos[:14], state.xpos[ids].ravel()])
    return np.array(out)


def result(x):
    u = correct(x, target[start * 10 : -1])
    costs = []
    for state in starts:
        z = roll(copy.copy(state), u)
        e = np.linalg.norm(z[:, 14:].reshape(-1, 21, 3) * 1000 - goal, axis=2)
        ang = (rot(z[:, 3:7]) * a[start + 1 :].inv()).magnitude() * 57.3
        dist = np.linalg.norm(z[:, :3] - p[start + 1 :], axis=1) * 1000
        mat = np.c_[e[:, TIPS].mean(1), e.mean(1) * 0.75, ang, dist * 0.65]
        y = np.max(mat, 1)
        costs.append(
            y.max() * 0.7
            + np.mean(y) * 0.25
            + mat.mean() * 0.2
            + np.mean((x / 25) ** 2)
        )
    return max(costs) * 0.7 + np.mean(costs) * 0.3


def optimize():
    rng = np.random.default_rng(23)
    std = np.tile(np.r_[10, 16, 12, 9, 8, 9, np.full(22, 13)], 2)
    mean = np.zeros(56)
    mean[:6] = [-3, 24, 9, -9, -4, 4]
    mean[28:34] = [-8, 48, 2, -9, -3, 7]
    best = 1000
    with mp.get_context("fork").Pool(12) as pool:
        for i in range(32):
            xs = rng.normal(mean, std, (60, len(mean)))
            ys = np.array(pool.map(result, xs, chunksize=1))
            elite = xs[ys.argsort()[:12]]
            mean = elite.mean(0)
            std = 0.65 * std + 0.35 * np.std(elite, axis=0)
            if ys.min() < best:
                best = ys.min()
                np.save(here / "optimized.npy", elite[0])
            print(i, ys.min(), best, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    m = mj.MjModel.from_xml_path(str(task.scene_xml))
    ids = keypoints(m, "left")
    goal = task.demo.hands["left"].joints_m[start + 1 :, MANO] * 1000
    p, q = task.demo.part_pose("s10021")
    a = rot(q)
    path = np.stack([left_path(task), right_path(task)], axis=1)
    _, target = controls(task, path)
    starts = []
    for before, current in np.load(here / "starts.npy"):
        d = mj.MjData(m)
        d.qpos[:] = current
        mj.mj_differentiatePos(m, d.qvel, 1 / 30, before, current)
        starts.append(d)
    optimize()
