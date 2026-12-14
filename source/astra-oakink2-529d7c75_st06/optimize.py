"""Nominal-scene search used to design the fixed plan. Not loaded during evaluation."""

import argparse
from multiprocessing import get_context

import h2r_io
import mujoco as mj
import numpy as np
from control import APPROACH, LIFT, build, carry, compliance, points, rotation
from scipy.optimize import least_squares


def simulate(start, commands, end):
    d = mj.MjData(model)
    d.qpos[15:18] = [0.62, -0.45, 1.0]
    d.qpos[7] = -0.06683739
    d.qpos[44:] = start
    states = []
    for t, u in enumerate(commands[: end * 10 + 1]):
        d.ctrl[-22:] = u[7:]
        d.qfrc_applied[-28:-25] = (
            300 * (u[:3] - d.qpos[44:47]) - 62.41 * d.qvel[-28:-25]
        )
        d.qfrc_applied[-25:-22] = (
            20 * (rotation(d.qpos[47:51]).inv() * rotation(u[3:7])).as_rotvec()
            - 4.06 * d.qvel[-25:-22]
        )
        if t % 10 == 0:
            states.append(d.qpos[:15].copy())
        mj.mj_step(model, d)
    return np.array(states)


def approach():
    d = mj.MjData(model)
    d.qpos[44:] = q
    ids = points(model)
    hand = task.demo.hands["right"].joints_m[
        0, [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
    ]

    def residual(y):
        d.qpos[51:] = q[7:] + y
        mj.mj_kinematics(model, d)
        err = (d.xpos[ids] - hand) * 1000
        return np.r_[err[4::4].ravel(), err.ravel() * 0.2, 100 * y]

    return least_squares(
        residual, np.zeros(22), bounds=model.jnt_range[-22:].T - q[7:]
    ).x.round(3)


def candidate(v):
    from grasp import R, quat

    force, thumb, mid, ring, px, py, z, down, tilt, bz = v
    new = cmd.copy()
    f = np.arange(len(cmd)) / 10
    ramp = np.interp(
        f,
        [0, 7, 16, 30, 45, 80, 115, 185, 207],
        [0, 0, 0.5, 0.9, 1, 1, 0.78, 0.78, 0.6],
    )
    delta = np.array([thumb, 0, mid, ring, 1 - mid - ring]) @ (
        J[:, 0] + py * J[:, 1]
    ) + down * (np.array([1, 0, -mid, -ring, mid + ring - 1]) @ J[:, 2])
    new[:, 7:] = (cmd[:, 7:] + (force * ramp[:, None]) * delta).clip(
        *model.actuator_ctrlrange[-22:].T
    )
    new[:, 0] += px * 0.001 * ramp
    new[:, 2] += z * 0.001 * ramp
    new[:, 3:7] = quat(
        R.from_rotvec(ramp[:, None] * [tilt, 0, bz]) * rotation(new[:, 3:7])
    )
    return new


def errors(states, part, column):
    p, r = task.demo.part_pose(task.demo.part_order[part])
    distance = (
        np.linalg.norm(states[:, column : column + 3] - p[: len(states)], axis=1) * 1000
    )
    angle = (
        rotation(states[:, column + 3 : column + 7]) * rotation(r[: len(states)]).inv()
    ).magnitude()
    return distance, angle


def lift_loss(v):
    s = simulate(q, candidate(v), 70)
    dist, angle = errors(s, 0, 0)
    hinge = task.demo.arrays["joint_tongs_hinge_rad"].reshape(-1)[: len(s)]
    loss = (dist + angle * 100 + np.abs(s[:, 7] - hinge) * 70)[40::5]
    return loss.mean() + loss[-1] * 0.5


def transfer_loss(v):
    s = simulate(initial, carry(model, base, J, v), 205)
    tong, ta = errors(s, 0, 0)
    dist, ang = errors(s, 2, 8)
    score = (dist + ang * 57.3 * 1.5 + tong * 0.3 + ta * 57.3 * 0.5)[90:]
    return score.mean() + 0.65 * score.max()


def search(loss, seed, lower, upper, sizes, rounds, elite, noise):
    rng = np.random.default_rng(seed)
    lo, hi = np.array(lower), np.array(upper)
    best = []
    with get_context("fork").Pool(8) as pool:
        for i in range(rounds):
            if i == 0:
                pop = rng.uniform(lo, hi, (sizes[0], len(lo)))
            else:
                x = np.array([v for _, v in best[:elite]])
                cov = np.cov(x.T) + np.diag(((hi - lo) * noise) ** 2)
                pop = rng.multivariate_normal(x.mean(0), cov, sizes[1]).clip(lo, hi)
            best = sorted(
                best + list(zip(pool.map(loss, pop), pop)), key=lambda x: x[0]
            )[:24]
            print(i, best[0][0], best[0][1].tolist(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--stage", choices=["lift", "transfer", "check"], required=True)
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    model = mj.MjModel.from_xml_path(str(task.scene_xml))
    q, cmd = build(task)
    J = compliance(model, q)
    initial = q.copy()
    initial[7:] += 0.75 * APPROACH
    base = candidate(LIFT)
    base[:, 7:] += (initial[7:] - q[7:]) * np.maximum(
        1 - np.arange(len(cmd))[:, None] / 60, 0
    )
    base[:, 7:] = base[:, 7:].clip(*model.actuator_ctrlrange[-22:].T)
    if args.stage == "lift":
        search(
            lift_loss,
            367,
            [1, 0.6, 0.05, 0.12, -10, -0.5, -6, -0.3, -0.04, -0.04],
            [7, 1.5, 0.50, 0.52, 5, 0.25, 3, 0.22, 0.04, 0.04],
            (72, 48),
            9,
            12,
            0.04,
        )
    elif args.stage == "transfer":
        search(
            transfer_loss,
            33,
            [0, 0.00, 0.05, 0.55, -12, -8, -5, -0.015, -0.085, -0.65, -10, -0.2],
            [11, 0.49, 0.55, 1.55, 15, 17, 12, 0.16, 0.06, 0.28, 8, 1],
            (100, 54),
            12,
            14,
            0.06,
        )
    else:
        from control import CARRY

        print(approach(), lift_loss(LIFT), transfer_loss(CARRY))
