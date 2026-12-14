"""Offline shooting on a private MuJoCo model of this demonstration."""

import argparse
import multiprocessing as mp
from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from plan import MANO, controls, inverse_kinematics, offset, points, rotation


def setup(task_path: Path) -> None:
    global m, d, ids, p, q, r, a, goal, base
    task = h2r_io.load_task(task_path)
    m = mj.MjModel.from_xml_path(str(task.scene_xml))
    d = mj.MjData(m)
    ids = np.array([points(m, s) for s in task.hand_sides])
    p, q = task.demo.part_pose("bottom")
    r = rotation(q)
    a = task.demo.arrays["joint_hinge_rad"].ravel()
    goal = np.stack(
        [task.demo.hands[s].joints_m[:, MANO] for s in task.hand_sides], axis=1
    )
    base = inverse_kinematics(task, m)


def rollout(ctrls, start, end, state, delay=0):
    mj.mj_setState(m, d, state, mj.mjtState.mjSTATE_INTEGRATION)
    row = d.qpos[8:].reshape(2, 29)
    vel = d.qvel[7:].reshape(2, 28)
    applied = d.qfrc_applied[7:].reshape(2, 28)
    rot = np.empty(3)
    history = np.empty((end - start, 66))
    for k in range(start * 10, end * 10):
        target = ctrls[max(0, k - delay) // 5]
        applied[:, :3] = 300 * (target[:, :3] - row[:, :3]) - 62.42 * vel[:, :3]
        for j in range(2):
            mj.mju_subQuat(rot, target[j, 3:7], row[j, 3:7])
            applied[j, 3:6] = 20 * rot - 4.066 * vel[j, 3:6]
        d.ctrl[:] = target[:, 7:].ravel()
        mj.mj_step(m, d)
        if k % 10 == 9:
            history[k // 10 - start] = d.qpos
    return history, save()


def save():
    flag = mj.mjtState.mjSTATE_INTEGRATION
    x = np.empty(mj.mj_stateSize(m, flag))
    mj.mj_getState(m, d, x, flag)
    return x


def start_state():
    mj.mj_resetData(m, d)
    d.qpos[:8] = np.r_[p[0], q[0], a[0]]
    d.qpos[8:] = base[0].ravel()
    mj.mj_forward(m, d)
    return save()


def commands(x):
    y = controls(x, m)
    z = np.repeat(y, 2, axis=0)
    z[1:-1:2] = (y[:-1] + y[1:]) * 0.5
    z[:, :, 3:7] /= np.linalg.norm(z[:, :, 3:7], axis=-1, keepdims=True)
    return z[1:]


def measure(path, start):
    f = slice(start + 1, start + len(path) + 1)
    pts = np.empty((len(path), 2, 21, 3))
    for i, row in enumerate(path):
        d.qpos[:] = row
        mj.mj_kinematics(m, d)
        pts[i] = d.xpos[ids]
    err = np.linalg.norm(pts - goal[f], axis=-1) * 1000
    pos = np.linalg.norm(path[:, :3] - p[f], axis=1) * 1e3
    angle = (r[f].inv() * rotation(path[:, 3:7])).magnitude() * 57.3
    hinge = abs(path[:, 7] - a[f]) * 57.3
    return np.c_[pos, angle, hinge, err.mean(-1), err[:, :, 4::4].mean(-1)]


def objective(params):
    x = offset(basis, frames, params, r)
    cmds = commands(x)
    scores = []
    for state, lag in inits:
        path, _ = rollout(cmds, start, end, state, lag)
        metrics = measure(path, start)
        e = metrics / [25, 13, 18, 35, 24, 24, 24]
        costs = np.minimum(e**2, 36) * [1.4, 1.6, 1, 0.18, 0.18, 0.5, 0.5]
        loss = (
            costs.mean(0).sum()
            + costs[-3:].mean(0).sum() * 0.28
            + np.maximum(e - 1, 0).max(axis=0).sum() * 0.35
        )
        scores.append(loss)
    return np.mean(scores) + 0.5 * max(scores) + 0.075 * (params**2).mean() / 100


def solve(name, initial, knots, iters, sd=10, count=48, delays=(2,)):
    global frames, start, end, basis, inits
    basis = initial
    frames = np.array(knots)
    start = frames[0] - 5
    end = frames[-1] - 4
    inits = [
        (rollout(commands(initial), 0, start, start_state(), lag)[1], lag)
        for lag in delays
    ]
    mu = np.zeros((len(frames), 2, 8))
    scale = np.ones_like(mu) * sd
    scale[0] = 0
    scale[-1] = 0
    best = np.inf
    winner = mu.copy()
    rng = np.random.default_rng(812 + start)
    with mp.get_context("fork").Pool(6) as pool:
        for k in range(iters):
            params = mu + scale * rng.normal(size=(count, *mu.shape))
            params[0] = mu
            if k > 0:
                params[1 : count // 3] = winner + (params[1 : count // 3] - mu) * 0.48
            scores = pool.map(objective, params, chunksize=2)
            order = np.argsort(scores)
            if scores[order[0]] < best:
                best = scores[order[0]]
                winner = params[order[0]].copy()
                np.savez(name, frames=frames, param=winner)
                x = offset(basis, frames, winner, r)
                path, _ = rollout(commands(x), start, end, *inits[0])
                print(
                    name,
                    k,
                    round(best, 3),
                    "max",
                    np.rint(measure(path, start).max(0)).astype(int),
                    "angle",
                    np.rint(path[::4, 7] * 57.3).astype(int),
                )
            good = params[order[: count // 6]]
            mu = good.mean(0)
            scale = 0.8 * scale + 0.2 * good.std(0)
    return offset(basis, frames, winner, r)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    setup(args.task)
    args.output.mkdir(parents=True, exist_ok=True)
    x = solve(args.output / "01-open", base, [30, 39, 44, 49, 53, 57, 62, 69], 26, 10)
    x = solve(args.output / "02-close", x, [59, 66, 71, 76, 82, 87, 95], 20, 12)
    x = solve(args.output / "03-lift", x, [78, 84, 91, 98, 104, 110, 116, 123], 32, 14)
    x = solve(
        args.output / "04-pass",
        x,
        [104, 112, 118, 124, 130, 136, 142, 148, 156],
        25,
        14,
    )
    x = solve(
        args.output / "05-lever", x, [141, 151, 160, 166, 171, 176, 183, 191], 25, 13
    )
    x = solve(
        args.output / "06-return", x, [176, 182, 190, 198, 205, 212, 220, 229], 22, 13
    )
    x = solve(
        args.output / "07-transfer",
        x,
        [204, 211, 216, 220, 225, 232, 238, 245, 253],
        25,
        16,
    )
    solve(
        args.output / "08-turn",
        x,
        [230, 239, 246, 252, 258, 263, 268, 273, 281],
        22,
        14,
    )


if __name__ == "__main__":
    main()
