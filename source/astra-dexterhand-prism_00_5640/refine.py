import argparse
import copy
import time

import h2r_io
import numpy as np
from search import Search


class Refine(Search):
    def scenarios(self, count):
        rng = self.rng
        worlds = []
        for i in range(count):
            m = copy.copy(self.m)
            m.geom_friction[:, 0] *= rng.uniform(0.76, 1.24)
            m.body_mass[1] *= rng.uniform(0.90, 1.10)
            m.body_ipos[1] += rng.uniform(-1, 1, 3) * [0.0025, 0.006, 0.002]
            m.dof_frictionloss[:] *= rng.uniform(0.74, 1.35, m.nv)
            m.dof_armature[:] *= rng.uniform(0.9, 1.1, m.nv)
            m.actuator_gainprm[:, 0] *= rng.uniform(0.95, 1.05, m.nu)
            m.actuator_biasprm[:, 1] = -m.actuator_gainprm[:, 0]
            m.actuator_biasprm[:, 2] *= rng.uniform(0.94, 1.06, m.nu)
            m.opt.gravity[:] += rng.normal(0, 0.45, 3)
            worlds.append(m)
        self.worlds = worlds
        self.bias = rng.uniform(-0.005, 0.005, (count, 1, 22))
        start = np.tile(self.initial, (count, 1))
        start[:, 1:4] += rng.normal(0, 0.001, (count, 3))
        command = np.tile(self.hold, (count, 75, 1)) + self.bias
        self.states = self.pool.rollout(worlds, self.data, start, command)[0][:, -1]
        print(np.round(self.pose(self.states), 1))

    def trial(self, samples, direction, repeats):
        n = len(samples)
        steps = 210
        cmds = self.control(samples, steps)
        seq = np.concatenate([cmds, np.tile(self.hold, (n, 75, 1))], axis=1)
        count = n * repeats
        index = self.rng.integers(len(self.worlds), size=count)
        w = [self.worlds[i] for i in index]
        clock = np.arange(steps + 75)
        delay = self.rng.choice([0, 5], size=(count, len(clock) // 5))
        ticks = np.maximum(0, (clock // 5) * 5 + 2 - delay[:, clock // 5])
        ctrl = seq[np.arange(n).repeat(repeats)[:, None], ticks] + self.bias[index]
        out, sens = self.pool.rollout(w, self.data, self.states[index], ctrl)
        pose = self.pose(out[:, 9::10])
        angle = np.rad2deg(np.unwrap(np.deg2rad(pose[:, :, 5]), axis=1))
        target = np.clip((np.arange(angle.shape[1]) - 1) / 19, 0, 1) * direction * 120
        err = np.abs(angle - target)
        dist = np.linalg.norm(pose[:, :, :3] - self.center, axis=2)
        tilt = np.linalg.norm(pose[:, :, 3:5], axis=2)
        tips = sens[:, 9::10].reshape(count, -1, 5, 3) * 1000 - self.center
        deviation = tips - np.array(
            [[25, -10, -10], [9, -32, 28], [9, -10, 27], [9, 12, 28], [9, 38, 30]]
        )
        spread = np.linalg.norm(
            deviation - deviation.mean(2, keepdims=True) * 0.6, axis=3
        ).mean(2)
        end = err[:, -1] + 1.6 * dist[:, -1] + 2 * tilt[:, -1]
        total = err + 0.55 * dist + tilt + 0.9 * spread
        cost = total.mean(1) + 0.38 * total.max(1) + 1.2 * end + 0.5 * spread.max(1)
        cost = cost.reshape(n, repeats)
        return (
            cost.mean(1) + 0.12 * cost.max(1) + 1.8 * np.mean(samples**2, axis=(1, 2)),
            pose.reshape(n, repeats, -1, 6),
            spread,
        )

    def refine(self, u, direction, path, rounds=100):
        self.rng = np.random.default_rng(125 + direction)
        self.scenarios(20)
        mean = u.flatten()
        cov = np.eye(len(mean)) * 0.095**2
        start = time.time()
        high = 1e5
        for i in range(rounds):
            n = 36
            repeats = 3 if i < 60 else 5
            samples = self.rng.multivariate_normal(mean, cov, n)
            samples[0] = mean
            loss, poses, spread = self.trial(
                samples.reshape(n, 5, 11), direction, repeats
            )
            order = loss.argsort()
            elite = samples[order[:8]]
            mean = elite.mean(0)
            cov = 0.89 * cov + 0.11 * np.cov(elite.T) + np.eye(len(mean)) * 0.00017
            print(
                i,
                round(time.time() - start, 1),
                loss.min().round(1),
                loss.mean().round(1),
                poses[0, :, -1, 5].round(1),
                np.round(spread.max(1).mean(), 1),
            )
            if i % 5 == 4:
                shape = mean.reshape(1, 5, 11)
                cost, tests, _ = self.trial(shape, direction, 36)
                print(
                    "test",
                    round(cost[0], 1),
                    np.percentile(tests[0, :, -1, 5], [0, 10, 50, 90, 100]).round(1),
                )
                if cost[0] < high:
                    high = cost[0]
                    np.savez(
                        path,
                        u=shape[0],
                        ctrl=self.control(shape, 210)[0],
                        poses=tests[0],
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task")
    p.add_argument("direction", type=int)
    p.add_argument("input")
    p.add_argument("output")
    args = p.parse_args()
    search = Refine(h2r_io.load_task(args.task), threads=5)
    search.refine(np.load(args.input)["u"], args.direction, args.output)
