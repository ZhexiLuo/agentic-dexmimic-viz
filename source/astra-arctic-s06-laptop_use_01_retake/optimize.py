"""Optimize short overlapping grasp phases in a local MuJoCo simulation."""

import argparse
import multiprocessing as mp
from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from plan import MANO, POINTS
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
PHASES = [
    ([21, 26, 31, 36, 42, 47], [0], 70, 0.62),
    ([38, 43, 48, 53, 58, 64], [0, 1], 75, 0.6),
    ([52, 57, 62, 67, 73, 78], [0, 1], 65, 0.54),
    ([66, 71, 76, 82, 88, 96], [0, 1], 65, 0.54),
    ([88, 94, 100, 108, 116, 124, 132], [0, 1], 50, 0.48),
    ([120, 130, 140, 150, 160, 170, 180], [0, 1], 40, 0.4),
    ([168, 178, 188, 198, 208, 214, 220], [0, 1], 50, 0.41),
    ([210, 215, 220, 225, 230, 235, 241], [0, 1], 60, 0.54),
    ([231, 236, 241, 246, 250, 255, 261], [0, 1], 85, 0.61),
    ([250, 255, 260, 265, 270, 275, 281], [0], 95, 0.65),
    ([271, 276, 281, 285, 289, 293, 298], [0, 1], 90, 0.65),
    ([287, 291, 295, 299, 303, 307, 311], [0, 1], 90, 0.7),
    ([302, 306, 310, 314, 318, 322, 326], [1], 90, 0.75),
    ([318, 322, 326, 330, 334, 338, 343], [0, 1], 85, 0.7),
    ([333, 338, 343, 348, 353, 358, 364], [0, 1], 65, 0.57),
    ([352, 357, 362, 367, 372, 377, 382], [0, 1], 70, 0.57),
    ([371, 376, 381, 386, 391, 396, 401], [0, 1], 75, 0.55),
    ([390, 395, 401, 407, 413, 419, 425], [0, 1], 65, 0.52),
    ([414, 419, 424, 429, 434, 439, 444], [0, 1], 75, 0.64),
    ([434, 439, 444, 449, 454, 459, 464], [0, 1], 75, 0.64),
    ([454, 459, 464, 469, 474, 479, 484], [0, 1], 65, 0.55),
    ([474, 479, 484, 489, 494, 499, 504], [0, 1], 80, 0.58),
    ([494, 499, 504, 509, 514, 519, 524], [0, 1], 65, 0.52),
    ([514, 524, 534, 544, 554, 564, 574], [0, 1], 40, 0.45),
    ([562, 570, 578, 586, 594, 602, 610], [0, 1], 50, 0.48),
    ([600, 605, 610, 615, 620, 625, 630], [0, 1], 70, 0.6),
    ([620, 625, 630, 635, 640, 645, 650], [0, 1], 70, 0.6),
    ([640, 645, 650, 655, 660, 665, 672], [0, 1], 60, 0.55),
]


def decode(x, knots, sides):
    out = nominal.copy()
    start = knots[0] * 10
    end = knots[-1] * 10
    t = np.arange(start, end) / 10
    x = x.reshape(len(knots) - 1, len(sides), -1)
    for k, s in enumerate(sides):
        u = out[start:end, s]
        w = np.array([np.interp(t, knots, np.r_[0, j]) for j in x[:, k].T]).T
        u[:, :3] += w[:, :3] * [0.034, 0.034, 0.046]
        u[:, 3:7] = (
            R.from_rotvec(w[:, 3:6] * 0.18) * R.from_quat(u[:, 3:7], scalar_first=True)
        ).as_quat(scalar_first=True)
        u[:, 7:12] += w[:, 6:11] * [0.42, 0.18, 0.45, 0.2, 0.42]
        for i, j in enumerate([12, 16, 20, 25]):
            u[:, j] += 0.27 * w[:, 11] + 0.21 * w[:, 15 + i]
            u[:, j + 1] += 0.14 * w[:, 12] + 0.1 * (i - 1.5) * w[:, 13]
            u[:, j + 2] += 0.38 * w[:, 14]
            u[:, j + 3] += 0.36 * w[:, 14]
        u[:, 7:] = u[:, 7:].clip(*model.actuator_ctrlrange[22 * s : 22 * s + 22].T)
    return out


def simulate(ctrl, start, end, state, trace=None):
    data = mj.MjData(model)
    data.qpos[:], data.qvel[:], data.qacc_warmstart[:] = state
    q = data.qpos[8:].reshape(2, 29)
    v = data.qvel[7:].reshape(2, 28)
    f = data.qfrc_applied[7:].reshape(2, 28)
    err = np.empty((2, 3))
    obj = []
    hands = []
    for i in range(start * 10, end * 10):
        if trace is not None:
            trace[i] = data.qpos
        u = ctrl[i]
        data.ctrl[:] = u[:, 7:].ravel()
        f[:, :3] = 300 * (u[:, :3] - q[:, :3]) - kd * v[:, :3]
        mj.mju_subQuat(err[0], u[0, 3:7], q[0, 3:7])
        mj.mju_subQuat(err[1], u[1, 3:7], q[1, 3:7])
        f[:, 3:6] = 20 * err - kr * v[:, 3:6]
        mj.mj_step(model, data)
        if i % 10 == 9:
            mj.mj_kinematics(model, data)
            obj.append(data.qpos[:8].copy())
            hands.append(data.xpos[indices])
    return (
        np.array(obj),
        np.array(hands),
        (data.qpos.copy(), data.qvel.copy(), data.qacc_warmstart.copy()),
    )


def cost(x):
    ctrl = decode(x, knots, sides)
    obj, hands, _ = simulate(ctrl, knots[0], knots[-1], state)
    sl = slice(knots[0] + 1, knots[-1] + 1)
    delta = np.linalg.norm(hands - target[sl], axis=-1)
    hand = delta.mean(2) / 0.04
    tip = delta[:, :, 4::4].mean(2) / 0.03
    ro = R.from_quat(obj[:, 3:7], scalar_first=True)
    orientation = (ro * rot[sl].inv()).magnitude()
    hinge = abs(obj[:, 7] - angle[sl])

    def err(a):
        return np.linalg.norm(
            obj[:, :3] - p[sl] + ro.apply(a) - rot[sl].apply(a), axis=1
        )

    surf = (
        err([0.085, 0.015, 0.024]) + err([0.16, 0.024, 0.15]) + err([0.02, 0.0, -0.1])
    ) / (3 * 0.05)
    ratios = np.column_stack([surf, orientation / 0.52, hinge / 0.52, hand, tip])
    penalty = np.maximum(0, ratios - 0.77) ** 2
    score = (
        1.4 * surf**2
        + orientation**2 * 2
        + hinge**2
        + 0.2 * (hand**2 + tip**2).sum(1)
        + 3 * penalty.sum(1)
    )
    return score.mean() + 0.35 * score.max() + 0.012 * np.mean(x * x)


def search(pool, mean, steps, sigma, seed):
    rng = np.random.default_rng(seed)
    n = len(mean)
    cov = np.eye(n)
    best = mean.copy()
    best_val = cost(mean)
    print("initial", best_val)
    for i in range(steps):
        scale = sigma * (0.11 + 0.89 * (1 - i / steps) ** 1.35)
        z = rng.standard_normal((31, n)) @ np.linalg.cholesky(cov).T
        candidates = np.vstack([mean, mean + scale * z])
        candidates[1:6] = best + 0.45 * scale * z[:5]
        values = np.array(pool.map(cost, candidates, chunksize=1))
        select = np.argsort(values)[:8]
        elite = candidates[select]
        step = (elite - mean) / scale
        cov = 0.90 * cov + 0.10 * (step.T @ step) / 8
        mean = 0.15 * mean + 0.85 * elite.mean(0)
        if values[select[0]] < best_val:
            best_val = values[select[0]]
            best = elite[0].copy()
        if i % 5 == 4:
            print(
                "iteration",
                i + 1,
                "best",
                round(best_val, 4),
                "median",
                round(np.median(values), 4),
            )
            np.save(HERE / f"phase{seed}.npy", best)
    return best


def setup(task_dir):
    global model, indices, kd, kr, p, rot, angle, target
    task = h2r_io.load_task(task_dir)
    model = mj.MjModel.from_xml_path(str(task_dir / "scene.xml"))
    indices = np.stack([POINTS, POINTS + 34])
    gains = list(task.robot.semantics["pose_servos"].values())
    kd = np.array([g["kd_translation"] for g in gains])[:, None]
    kr = np.array([g["kd_rotation"] for g in gains])[:, None]
    p, r = task.demo.part_pose("bottom")
    rot = R.from_quat(r, scalar_first=True)
    angle = (
        rot.inv() * R.from_quat(task.demo.part_pose("top")[1], scalar_first=True)
    ).magnitude()
    target = np.stack(
        [task.demo.hands[s].joints_m[:, MANO] for s in ("left", "right")], axis=1
    )


def main():
    global nominal, knots, sides, state
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=len(PHASES))
    args = parser.parse_args()
    setup(args.task)
    with np.load(HERE / "plan.npz") as a:
        path, nominal = a["path"], a["ctrl"]
    q0 = model.qpos0.copy()
    q0[8:] = path[0].ravel()
    init = (q0, np.zeros(model.nv), np.zeros(model.nv))
    for phase, (knots, sides, steps, sigma) in enumerate(PHASES[: args.stop]):
        state = simulate(nominal, 0, knots[0], init)[2]
        start = np.zeros((len(knots) - 1, len(sides), 19))
        if phase == 0:
            start[1:, 0, 2] = 0.84
            start[1:, 0, 3] = 0.38
            start[1:, 0, 6:9] = [0.45, 0.74, 1.5]
            start[1:, 0, 12] = -0.6
            start[1:, 0, 14] = 0.7
        if phase >= args.start:
            with mp.get_context("fork").Pool(8) as pool:
                best = search(pool, start.ravel(), steps, sigma, phase)
        else:
            best = np.load(HERE / f"phase{phase}.npy")
        nominal = decode(best, knots, sides)
        print("phase", phase, "done")
    trace = np.empty((knots[-1] * 10, model.nq))
    simulate(nominal, 0, knots[-1], init, trace)
    np.savez(HERE / "tuned.npz", initial=path[0], ctrl=nominal, trace=trace)


if __name__ == "__main__":
    main()
