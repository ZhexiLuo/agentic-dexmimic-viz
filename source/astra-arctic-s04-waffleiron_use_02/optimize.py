"""Short-horizon contact optimization of wrist target splines."""

import argparse
from multiprocessing import get_context
from pathlib import Path

import cma
import h2r_io
import mujoco as mj
import numpy as np
from plan import HERE, MANO, TIPS, keypoints
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation

knots = np.array(
    [
        38,
        44,
        50,
        55,
        60,
        65,
        70,
        75,
        80,
        85,
        90,
        95,
        100,
        105,
        110,
        115,
        120,
        125,
        130,
        135,
        140,
        145,
        150,
        155,
        160,
        165,
        170,
    ]
)
step = 5


def load(task, baseline=False):
    global m, pose, cmd, ids, points, rot, center, angle, frame
    m = mj.MjModel.from_xml_path(str(task.scene_xml))
    plan = np.load(HERE / ("plain.npz" if baseline else "plan.npz"))
    pose, cmd = plan["ref"], plan["cmd"]
    demo = task.demo
    ids = np.stack([keypoints(m, s) for s in task.hand_sides])
    points = np.stack([demo.hands[s].joints_m[:, MANO] for s in task.hand_sides], 1)
    frame = np.arange(len(cmd)) / 10
    p, b = demo.part_pose("bottom")
    angle = demo.arrays["joint_hinge_rad"].reshape(-1)
    rot = Rotation.from_quat(b, scalar_first=True)
    center = p + rot.apply([0.095, 0.02, 0.046])


def prior():
    grip = np.interp(knots, [38, 47, 52, 65, 74, 85], [0, 3, 10, 9, 2, 0])
    weight = np.interp(
        knots,
        [38, 49, 55, 61, 67, 77, 85, 100, 160, 170],
        [0, 0, 6, 7, 6, 6, 6, 6, 6, 0],
    )
    force = (
        rot[knots].apply([1, 0, 0])[:, None, :]
        * np.array([-1, 1])[None, :, None]
        * grip[:, None, None]
    )
    force[:, :, 2] += weight[:, None]
    force[:, :, 1] += np.interp(knots, [38, 50, 60, 72, 85], [0, 0, 2, 2, 0])[:, None]
    return force


def control(force):
    u = cmd.copy()
    ticks = (frame >= knots[0]) & (frame <= knots[-1])
    u[ticks, :, :3] += interp1d(knots, force, axis=0)(frame[ticks]) / 300
    return u


def advance(state, u, start, end, variant=0):
    m = worlds[variant]
    d = mj.MjData(m)
    d.qpos[:], d.qvel[:] = state
    diff = np.empty(3)
    states = []
    for tick in range(start * 10, end * 10):
        if tick % 10 == 0:
            states.append(d.qpos.copy())
        if tick % step == 0:
            goal = u[tick + 2]
            d.ctrl[:] = goal[:, 7:].ravel()
        for i, (q, v) in enumerate(((8, 7), (37, 35))):
            mj.mju_subQuat(diff, goal[i, 3:7], d.qpos[q + 3 : q + 7])
            d.qfrc_applied[v : v + 3] = (
                300
                * (1 + [0, 0.025, -0.025][variant])
                * (goal[i, :3] - d.qpos[q : q + 3])
                - 62.42 * d.qvel[v : v + 3]
            )
            d.qfrc_applied[v + 3 : v + 6] = 20 * diff - 4.07 * d.qvel[v + 3 : v + 6]
        mj.mj_step(m, d)
    return np.array(states), (d.qpos.copy(), d.qvel.copy())


def errors(x, start):
    s = slice(start, start + len(x))
    d = mj.MjData(m)
    pos = []
    for q in x:
        d.qpos[:] = q
        mj.mj_kinematics(m, d)
        pos.append(d.xpos[ids])
    e = np.linalg.norm(pos - points[s], axis=3)
    r = Rotation.from_quat(x[:, 3:7], scalar_first=True)
    dist = np.linalg.norm(x[:, :3] + r.apply([0.095, 0.02, 0.046]) - center[s], axis=1)
    ang = (rot[s].inv() * r).magnitude()
    joint = np.abs(x[:, 7] - angle[s])
    return np.c_[
        dist / 0.04,
        ang / 0.45,
        joint / 0.44,
        e.mean(2) / 0.04,
        e[:, :, TIPS].mean(2) / 0.03,
    ]


def evaluate(task):
    state, force, first, end, offset, variant, baseline = task
    force = force.copy()
    force[first : first + len(offset)] += offset
    start = knots[first - 1]
    x, _ = advance(state, control(force), start, end, variant)
    err = errors(x, start)
    w = np.array([1.6, 1.1, 0.35, 0.2, 0.2, 0.55, 0.55])
    if baseline:
        w[2] = 0.7
    else:
        err[:, 2] = np.minimum(err[:, 2], 2.5)
    loss = np.sum(w * (err**2 + 6 * np.maximum(err - 0.78, 0) ** 2), axis=1)
    distance = 0
    if not baseline and 80 <= start <= 105:
        d = mj.MjData(m)
        for k in range(max(start, 93), min(end, 113)):
            d.qpos[:] = x[k - start]
            mj.mj_kinematics(m, d)
            tip = d.xmat[2].reshape(3, 3).T @ (d.xpos[ids[1, 4]] - d.xpos[2])
            aim = np.array([0.211 if k < 96 else 0.196, 0.034, 0.048])
            distance += 0.03 * np.sum(((tip - aim) / 0.016) ** 2)
    return (
        loss.mean()
        + 0.16 * loss.max()
        + 0.12 * loss[-4:].mean()
        + 0.006 * np.mean(offset**2)
        + distance
    )


def initial():
    q = m.qpos0.copy()
    q[7] = angle[0]
    q[8:] = pose[0].ravel()
    return q, np.zeros(m.nv)


def variants():
    global worlds
    import copy

    worlds = [m, copy.copy(m), copy.copy(m)]
    for world, scale, mu in zip(worlds[1:], [1.075, 0.93], [0.84, 1.16]):
        world.body_mass[1:3] *= scale
        world.body_inertia[1:3] *= scale
        world.geom_friction[:, 0] *= mu
        mj.mj_setConst(world, mj.MjData(world))


def optimize(baseline):
    variants()
    if baseline:
        force = prior()
        stages = [
            (1, 5, 65, 32, 2.0),
            (4, 5, 80, 50, 2.0),
            (7, 5, 95, 50, 2.5),
            (10, 5, 110, 50, 3.0),
            (13, 5, 125, 45, 3.0),
            (16, 5, 140, 45, 3.0),
            (19, 5, 155, 45, 3.0),
        ]
    else:
        force = np.load(HERE / "base.npy")
        for k in range(11, 17):
            force[k, 1] += rot[knots[k]].apply(
                [0 if k < 12 else -4, 5 if k < 14 else 0, -2]
            )
        stages = [
            (4, 5, 80, 25, 1.0),
            (7, 5, 95, 35, 1.25),
            (10, 5, 108, 35, 1.2),
        ]
    n = 1 if baseline else 3
    with get_context("fork").Pool(6) as pool:
        for first, count, end, niter, sigma in stages:
            states = [
                advance(initial(), control(force), 0, knots[first - 1], v)[1]
                for v in range(n)
            ]
            es = cma.CMAEvolutionStrategy(
                np.zeros(6 * count),
                sigma,
                {"seed": 41 + first, "popsize": 12, "verbose": -9, "verb_log": 0},
            )
            for i in range(niter):
                params = es.ask()
                args = [
                    (state, force, first, end, x.reshape(count, 2, 3), v, baseline)
                    for x in params
                    for v, state in enumerate(states)
                ]
                costs = np.array(pool.map(evaluate, args)).reshape(-1, n).mean(1)
                es.tell(params, costs)
                if i % 10 == 0:
                    print(first, i, es.result.fbest, flush=True)
            force[first : first + count] += es.result.xbest.reshape(count, 2, 3)
    return force


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    load(h2r_io.load_task(args.task), args.baseline)
    force = optimize(args.baseline)
    np.save(HERE / ("base.npy" if args.baseline else "force.npy"), force)
