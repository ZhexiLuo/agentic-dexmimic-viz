import argparse
import time
from pathlib import Path

import h2r_io
import numpy as np
from grasp import quat, rotation, wrist_frame
from plan import CENTERS, MANO, generate
from scipy.spatial.transform import Rotation
from worlds import Worlds


class Planner:
    def __init__(self, task, n, scenario=None, tilt_cost=0.0, center_cost=0.0):
        self.t0 = time.time()
        self.p, self.q = task.demo.part_pose("prism")
        self.h = task.demo.hands["left"].joints_m[:, MANO]
        init, ctrl, pos, rot, phase = generate(task)
        self.base = np.c_[
            np.repeat(pos, 2, axis=0), np.repeat(quat(rot), 2, axis=0), ctrl[2::5]
        ]
        self.init = init
        self.phase = phase
        self.scenario = scenario
        self.tilt_cost = tilt_cost
        self.center_cost = center_cost
        self.wide = False
        self.finish = False
        self.surface = None
        seeds = range(100, 105) if scenario is None else [scenario]
        self.b = Worlds(task, init, n, seeds)
        self.n = n
        self.s = self.b.size
        self.rng = np.random.default_rng(610)
        self.knots = 4
        self.params = 18
        self.action = np.tile(self.base[:, None], (1, self.s, 1))
        self.trace = np.zeros((600, self.s, 4))
        self.states = np.empty((600, self.s, self.b.batch.nstate))
        self.states[0] = self.b.start[: self.s]
        self.forbidden = {tick // 10 + i for tick in self.b.pulses for i in [0, 1]}

    def candidates(self, start, length, z):
        k = 2 * length
        weights = np.maximum(0, 1 - abs(np.linspace(0, 3, k)[:, None] - np.arange(4)))
        x = np.einsum("tk,bkd->tbd", weights, z)
        u = self.action[start * 2 : start * 2 + k, self.b.ids].copy()
        u[:, :, :3] += 0.026 * x[:, :, :3]
        turns = x[:, :, 3:6] * [0.18, 0.31, 0.18]
        a = rotation(u[:, :, 3:7].reshape(-1, 4)) * Rotation.from_rotvec(
            turns.reshape(-1, 3)
        )
        u[:, :, 3:7] = quat(a).reshape(k, -1, 4)
        u[:, :, 7:12] += x[:, :, 6:11] * [0.065, 0.055, 0.115, 0.07, 0.115]
        for i, j in enumerate([12, 16, 20, 25]):
            sign = (-1) ** i
            u[:, :, j] += (
                x[:, :, 11] * 0.065
                + sign * x[:, :, 14] * 0.037
                + (i - 1.5) * x[:, :, 16] * 0.025
            )
            u[:, :, j + 1] += x[:, :, 17] * 0.028
            u[:, :, j + 2] += x[:, :, 12] * 0.14 + sign * x[:, :, 15] * 0.1
            u[:, :, j + 3] += x[:, :, 13] * 0.13
        u[:, :, 7:] = np.clip(u[:, :, 7:], self.b.low, self.b.high)
        return u

    def cost(self, start, v, points):
        nt, nb = v.shape[:2]
        s = slice(start + 1, start + 1 + nt)
        oh = rotation(v[:, :, 3:7].reshape(-1, 4))
        wrist = rotation(v[:, :, 10:14].reshape(-1, 4))
        delta = points - self.h[s, None]
        pe = np.linalg.norm(delta, axis=3) * 1000
        angle = (
            2
            * np.arccos(
                np.minimum(1, np.abs(np.sum(v[:, :, 3:7] * self.q[s, None], axis=2)))
            )
            * 57.29578
        )
        dp = np.linalg.norm(v[:, :, :3] - self.p[s, None], axis=2) * 1000
        if self.surface is not None and start >= 558:
            relative = (
                oh.as_matrix().reshape(nt, nb, 3, 3)
                - rotation(self.q[s]).as_matrix()[:, None]
            )
            displacement = v[:, :, :3] - self.p[s, None]
            diff = relative @ self.surface.T + displacement[:, :, :, None]
            dp = np.linalg.norm(diff, axis=2).mean(2) * 880
        errors = np.stack([dp, angle, pe.mean(2), pe[:, :, 4::4].mean(2)], axis=2)
        center = (
            wrist.inv()
            .apply((v[:, :, :3] - v[:, :, 7:10]).reshape(-1, 3))
            .reshape(nt, nb, 3)
            * 1000
        )
        R = (
            (wrist.inv() * oh * wrist_frame([1, 0, 0, 0]))
            .as_matrix()
            .reshape(nt, nb, 3, 3)
        )
        goal = np.deg2rad(self.phase[s, None])
        phase = np.arctan2(R[:, :, 0, 2], R[:, :, 2, 2]) - goal
        twist = abs(np.arctan2(np.sin(phase), np.cos(phase))) * 57.29578
        tilt = np.arccos(np.minimum(1, R[:, :, 1, 1])) * 57.3
        shift = np.linalg.norm((center - [39, -7, 121]) * [0.8, 1, 0.75], axis=2)
        scale = errors / [44, 29, 39.5, 29.6]
        peak = scale.max(2)
        reg = (scale**2).sum(2)
        grasp = 0.002 * twist**2 + 0.008 * tilt**2 + 0.0028 * shift**2
        if self.scenario is not None:
            grasp += 0.013 * (center[:, :, 1] + 7) ** 2 + 0.0015 * twist**2
            grasp += self.tilt_cost * tilt**2
            grasp += self.center_cost * (center[:, :, 0] - 39) ** 2
        score = reg + 0.72 * grasp + 30 * np.maximum(0, peak - 0.87) ** 2
        total = (
            score.mean(0)
            + 0.7 * score[-3:].mean(0)
            + 35 * np.maximum(0, peak.max(0) - 0.90) ** 2
        )
        total += 60 * np.maximum(0, peak.max(0) - 1)
        return total, errors, np.stack([twist, tilt, shift], axis=2)

    def window(self, start, length, rounds, prefix=0):
        n, s = self.n, self.s
        state = self.states[start, self.b.ids]
        prev = self.action[start * 2 - 1, self.b.ids] if start else self.init
        best = np.full(s, 1e6)
        center = np.zeros((s, self.knots, self.params))
        champion = center.copy()
        top_u = self.action[start * 2 : (start + length) * 2].copy()
        top_e = np.zeros((length, s, 4))
        top_r = np.zeros((length, s, 3))
        top_x = np.zeros((length, s, self.states.shape[2]))
        for g in range(rounds):
            z = self.rng.normal(size=(n, s, self.knots, self.params))
            z[1::2, ..., 6:] *= 0.35
            if self.wide and 290 <= start < 320:
                z[::2, ..., 6:] *= 3.6
            z *= max(0.19, 0.9 * (0.83**g))
            z += center
            z[0] = champion
            z[1] = center
            u = self.candidates(
                start, length, z.reshape(n * s, self.knots, self.params)
            )
            v, pts, states = self.b.rollout(state, prev, u, start)
            cost, err, rel = self.cost(start, v, pts)
            if prefix:
                peak = (err[:prefix] / [44, 29.8, 39.8, 29.8]).max((0, 2))
                cost += (
                    1200 * np.maximum(0, peak - 1)
                    + 200 * np.maximum(0, peak - 0.97) ** 2
                )
            cost = cost.reshape(n, s) + 0.35 * (z**2).mean((2, 3))
            rank = cost.argsort(0)
            ix = rank[0] * s + np.arange(s)
            win = cost.min(0) < best
            chosen = ix[win]
            top_e[:, win] = err[:, chosen]
            top_u[:, win] = u[:, chosen]
            top_r[:, win] = rel[:, chosen]
            top_x[:, win] = states[:, chosen]
            best = np.minimum(best, cost.min(0))
            champion[win] = z[rank[0, win], np.arange(s)[win]]
            center = 0.4 * champion + 0.6 * z[rank[:4], np.arange(s)].mean(0)
            if (
                g >= 2
                and (top_e.max((0, 1)) < [41, 27.5, 39.0, 29.0]).all()
                and best.max() < 10
            ):
                break
        return top_u, top_e, top_r, top_x, best

    def plan(
        self, out, resume=None, start=0, stop=599, coarse=False, fine=False, visit=1
    ):
        if resume:
            prior = np.load(resume)
            seed_actions = prior["actions"]
            if self.scenario is not None and seed_actions.shape[1] == 5:
                seed_actions = seed_actions[:, [self.scenario - 100]]
            self.action[: start * 2] = seed_actions[: start * 2]
            v, pts, x = self.b.rollout(
                self.b.start, self.init, self.action[: start * 2, self.b.ids], 0
            )
            self.states[1 : start + 1] = x[:, : self.s]
            self.trace[1 : start + 1] = self.cost(0, v, pts)[1][:, : self.s]
            print("prefix", start, self.trace.max((0, 1)))
        history = [start]
        retries = {}
        if start == stop:
            return
        while start < 599:
            retry = retries.get(start, 0)
            length = min(17 + min(retry, 4), 599 - start)
            end = min(start + (5 if fine and 235 <= start < 330 else 8), 599)
            while end in self.forbidden and end < 599:
                end += 1
            if self.finish and start >= 558:
                end = 599 if start >= 590 else start + 4
                while end in self.forbidden and end < 599:
                    end += 1
                length = min(599 - start, 13)
                u, e, r, x, c = self.window(start, length, 24, end - start + 4)
            elif fine and 235 <= start < 330:
                length = min(13 + min(retry, 5), 599 - start)
                u, e, r, x, c = self.window(
                    start, length, 17 + min(retry * 3, 9), end - start + 3
                )
            elif coarse:
                u, e, r, x, c = self.window(start, length, 10)
            else:
                u, e, r, x, c = self.window(
                    start, length, 12 + min(retry * 3, 9), end - start
                )
            peak = e[: end - start].max((0, 1))
            if not coarse and np.any(peak > [44, 29.91, 39.95, 29.95]):
                print(
                    "back",
                    start,
                    end,
                    round(time.time() - self.t0, 1),
                    peak.round(2),
                    retry,
                )
                retries[start] = retry + 1
                if retry >= 1:
                    for _ in range(min(1 + retry // 2, len(history) - 1)):
                        history.pop()
                    start = history[-1]
                    self.action[2 * start : 2 * end + 34] = self.base[
                        2 * start : 2 * end + 34, None
                    ]
                continue
            self.action[start * 2 : (start + length) * 2] = u
            self.states[start + 1 : start + length + 1] = x
            self.trace[start + 1 : start + length + 1] = e
            print(
                start,
                end,
                "t",
                round(time.time() - self.t0, 1),
                "cost",
                c.round(1),
                "peak",
                e[: end - start].max((0, 1)).round(1),
                "end",
                r[-1].max(0).round(1),
            )
            start = end
            history.append(end)
            temp = Path(out).with_suffix(".temp.npz")
            np.savez(
                temp, initial=self.init, actions=self.action, trace=self.trace, end=end
            )
            temp.replace(out)
            if end == stop:
                visit -= 1
                if visit == 0:
                    break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    parser.add_argument("out")
    parser.add_argument("--population", type=int, default=12)
    parser.add_argument("--resume")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=599)
    parser.add_argument("--visit", type=int, default=1)
    parser.add_argument("--coarse", action="store_true")
    parser.add_argument("--fine", action="store_true")
    parser.add_argument("--scenario", type=int)
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--finish", action="store_true")
    parser.add_argument("--surface", type=Path)
    parser.add_argument("--last-center", type=int, default=596)
    parser.add_argument("--tilt-cost", type=float, default=0.0)
    parser.add_argument("--center-cost", type=float, default=0.0)
    parser.add_argument("--reverse-centers", type=int, nargs=2, default=CENTERS[5:7])
    args = parser.parse_args()
    CENTERS[5:7] = args.reverse_centers
    CENTERS[-1] = args.last_center
    planner = Planner(
        h2r_io.load_task(args.task),
        args.population,
        args.scenario,
        args.tilt_cost,
        args.center_cost,
    )
    planner.wide = args.wide
    planner.finish = args.finish
    if args.surface:
        planner.surface = np.load(args.surface)["points"][0]
    planner.plan(
        args.out, args.resume, args.start, args.stop, args.coarse, args.fine, args.visit
    )
