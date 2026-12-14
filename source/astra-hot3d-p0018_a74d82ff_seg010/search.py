"""Optional isolated-grasp search. The four selected settings are in motion.py."""

import argparse
from multiprocessing import Pool

import h2r_io
import mujoco as mj
import numpy as np
from grasp import configuration
from kinematics import ORDER, TIPS, Hand, matrix, transform
from motion import command, profile, velocity
from plan import log, ramp, sample

STAGES = [(0, 0, 53), (51, 56, 83), (77, 82, 104), (97, 103, 164)]


class Screen:
    def __init__(self, task):
        self.m = mj.MjModel.from_xml_path(str(task.scene_xml))
        self.hands = [Hand(self.m, side) for side in task.hand_sides]
        p, qr = task.demo.part_pose("target")
        self.p, self.r = p, matrix(qr)
        self.t = np.arange(10 * (len(p) - 1) + 1) / 10
        self.obj = sample(np.c_[p, qr], self.t, 1.45)
        self.goals = np.stack(
            [task.demo.hands[s].joints_m[:, ORDER] for s in task.hand_sides], axis=1
        )
        self.local = (self.goals - p[:, None, None]) @ self.r[:, None]
        self.mass = self.m.body_mass[1]

    def build(self, i, params):
        hand = self.hands[1 - i % 2]
        cfg = configuration(i, params[:8], hand, self.local[:, 1 - i % 2])
        path, _, _, _ = profile(i, hand, cfg, self.t, self.obj)
        if i:
            path = transform(self.obj[:, :3], matrix(self.obj[:, 3:7]), cfg[0])
        a, b = (
            params[8:]
            if len(params) == 10
            else [(6, 12), (50, 54), (77, 81), (96, 101)][i]
        )
        close = ramp(self.t, a, b)
        targets, v = command(
            self.m, path, close[:, None] * cfg[1], self.obj, close, hand.side
        )
        return path, targets, v

    def simulate(self, i, trial, friction, scale):
        m = self.m
        path, targets, v = trial
        start, _, end = STAGES[i]
        j = 1 - i % 2
        h = self.hands[j]
        m.geom_friction[:, 0] = friction
        m.body_mass[1] = self.mass * scale
        d = mj.MjData(m)
        d.qpos[:7] = self.obj[start * 10]
        d.qpos[h.s] = path[start * 10]
        d.qpos[self.hands[1 - j].s.start] = 2.0
        if start:
            d.qvel[:6] = velocity(self.obj)[start * 10]
            d.qvel[h.v] = v[start * 10]
        rv = np.zeros(3)
        states = []
        for tick in range(start * 10, end * 10 + 1):
            if tick % 10 == 0:
                states.append(d.qpos.copy())
            u = targets[tick]
            d.ctrl[j * 22 : (j + 1) * 22] = u[7:]
            pose = d.qpos[h.s]
            speed = d.qvel[h.v]
            f = d.qfrc_applied[h.v]
            f[:3] = 300 * (u[:3] - pose[:3]) - 62.42 * speed[:3]
            mj.mju_subQuat(rv, u[3:7], pose[3:7])
            f[3:6] = 20 * rv - 4.065 * speed[3:6]
            mj.mj_step(m, d)
        m.body_mass[1] = self.mass
        return np.asarray(states)

    def assess(self, i, states):
        start, k, end = STAGES[i]
        sl = slice(start, end + 1)
        j = 1 - i % 2
        h = self.hands[j]
        points = np.array([h.fk(row[h.s]) for row in states])
        err = np.linalg.norm(points - self.goals[sl, j], axis=2)[k - start :] * 1000
        delta = states[:, :3] - self.p[sl]
        r = matrix(states[:, 3:7])
        angle = log(self.r[sl].transpose(0, 2, 1) @ r)

        def offset(y):
            return (
                np.linalg.norm(
                    delta + (r - self.r[sl]) @ np.array([-0.014, y, -0.002]), axis=1
                )
                * 1000
            )

        return np.round(
            [
                max(offset(0.08)[k - start :]),
                max(np.linalg.norm(angle[k - start :], axis=1)) * 57.3,
                err.mean(1).max(),
                err[:, TIPS].mean(1).max(),
                offset([0.09, 0.22, 0.15, 0.15][i])[-6:].mean(),
                np.linalg.norm(delta, axis=1).max() * 1000,
            ],
            2,
        )

    def evaluate(self, args):
        i, params = args
        trial = self.build(i, params)
        refine = len(params) == 10
        cases = (
            [(0.82, 1.05), (1.16, 0.95), (1.0, 1.0)]
            if refine
            else [(0.82, 1.0), (1.16, 1.0)]
        )
        results = []
        for mu, scale in cases:
            s = self.assess(i, self.simulate(i, trial, mu, scale))
            results.append(s)
            if s[0] > (55 if refine else 90) or s[1] > (38 if refine else 60):
                break
        e = np.max(results, 0)
        score = e @ np.array([0.3, 0.7, 0.15, 0.3, 0.85, 0.1]) + np.maximum(
            e - [32, 19, 32, 24, 10, 45], 0
        ) @ np.array([1, 1.3, 2.8, 4, 0.6, 0.1])
        return [i, round(score, 2), *params, *e]


def grid(n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        for i in range(4):
            angle = rng.uniform(
                *[(-0.92, 0.18), (-0.35, 0.55), (-0.6, 0.6), (-0.4, 0.6)][i]
            )
            yield (
                i,
                tuple(
                    np.round(
                        [
                            angle,
                            rng.uniform(0, 14),
                            rng.uniform(-7, 9),
                            rng.uniform(16, 20),
                            rng.uniform(0.25, 0.68),
                            rng.uniform(9, 20),
                            rng.uniform(0.75, 1.3),
                            rng.uniform(-7, 8),
                        ],
                        3,
                    )
                ),
            )


def init(task):
    global screen
    screen = Screen(h2r_io.load_task(task))


def evaluate(args):
    return screen.evaluate(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--samples", type=int, default=180)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    rng = np.random.default_rng(17)
    with Pool(args.workers, initializer=init, initargs=(args.task,)) as pool:
        coarse = []
        for row in pool.imap(evaluate, grid(args.samples, 47)):
            print(*row, flush=True)
            if row[0] == 0:
                coarse.append(row)
        best = np.array(
            [row[2:10] + [6, 12] for row in sorted(coarse, key=lambda row: row[1])[:6]]
        )
        results = []
        for ii in range(args.rounds):
            params = (
                best[rng.integers(len(best), size=85)]
                + rng.normal(size=(85, 10))
                * [0.11, 1.6, 1.3, 0.65, 0.047, 1.5, 0.08, 2.2, 1.0, 0.7]
                * 0.84**ii
            )
            for row in pool.imap(evaluate, [(0, x) for x in params.round(4)]):
                print(*row, flush=True)
                results.append(row)
            best = np.array(sorted(results, key=lambda row: row[1])[:9])[:, 2:12]


if __name__ == "__main__":
    main()
