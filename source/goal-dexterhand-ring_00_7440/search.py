import argparse
import time
from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from motion import IDS, J, Plan, quat
from plant import Plant
from scipy.spatial.transform import Rotation as R


def rot(q):
    return R.from_quat(q[..., [4, 5, 6, 3]])


def errors(m, q, hand, plan, idx, points):
    shape = q.shape[:2]
    y = q.reshape(-1, 36)
    r = rot(y)
    ref = plan.o[idx]
    d = r.inv() * ref
    delta = y[:, :3] - plan.p[idx]
    epos = np.linalg.norm(
        delta[:, None, :]
        + points @ (r.as_matrix() - ref.as_matrix()).transpose(0, 2, 1),
        axis=-1,
    ).mean(1)
    out = np.empty((len(y), 21, 3))
    for z, pts in zip(y, out):
        hand.qpos[:36] = z
        mj.mj_kinematics(m, hand)
        pts[:] = hand.xpos[IDS]
    e = np.linalg.norm(out - plan.h[idx], axis=2)
    return np.stack(
        [
            epos / 0.05,
            d.magnitude() * (6 / np.pi),
            e.mean(1) / 0.04,
            e[:, 4::4].mean(1) / 0.03,
        ],
        1,
    ).reshape(*shape, 4)


class Search:
    def __init__(self, task, seed, points):
        self.plan = p = Plan(task)
        offset, n, wide = {
            "100": [810, 24, 1],
            "101": [2010, 24, 1],
            "102": [810, 24, 1],
            "103": [410, 28, 0],
            "104": [1610, 24, 1],
        }[str(seed)]
        self.n = n
        self.wide = wide
        self.sim = Plant(task.path, seed, p.start, n)

        self.points = points
        self.rng = np.random.default_rng(offset + seed)
        self.base = np.stack(
            [
                np.r_[x, quat(w)]
                for x, w in [p.feedforward(min(i, 599)) for i in range(1, 601)]
            ]
        )
        self.pre = np.stack(
            [
                p.fingers("init", k, min(round(k / 10) + 1, 82), None)
                for k in range(0, 900, 3)
            ]
        )
        self.m = p.hand.model
        self.hand = mj.MjData(self.m)
        self.std = np.array(
            [
                0.065,
                0.060,
                0.075,
                0.065,
                0.075,
                0.06,
                0.06,
                0.085,
                0.09,
                0.08,
                0.05,
                0.1,
                0.085,
                0.07,
                0.055,
                0.1,
                0.10,
                0.04,
                0.08,
                0.06,
                0.09,
                0.09,
            ]
        )
        self.start = np.tile(p.start, (n, 2, 1))
        self.zero = np.zeros((n, 29))
        self.init = (self.sim.save(), self.start, self.zero)
        self.t0 = time.time()

    def aim(self, k, prev, expand):
        p = self.plan
        q = self.sim.q
        n = len(q)
        i = k // 10
        j = min(i + 5, 599)
        r = rot(q)
        w = rot(q[:, 7:])
        rel = w.inv() * r
        diff = (p.target[j] * (p.rot[j] * rel).inv()).as_rotvec()
        mag = np.linalg.norm(diff, axis=1, keepdims=True)
        corr = diff * np.clip(
            1 - (0.30 if self.wide else 0.28) / (mag + 0.0001), 0.12, 0.95
        )
        drift = prev[:, :3]
        wc = R.from_rotvec(corr) * p.rot[j]
        c = w.inv().apply(q[:, :3] - q[:, 7:10])
        tip = np.stack([p.hand.points(v)[4::4].mean(0) for v in q[:, 14:36]]) @ J.T
        target = p.h[j, 4::4].mean(0) - wc.apply(tip)
        pos = p.p[j] - wc.apply(c)
        delta = pos - target
        target += delta * np.maximum(
            0.06, 1 - 0.030 / (np.linalg.norm(delta, axis=1, keepdims=True) + 1e-6)
        )
        desired = target - p.pos[j]
        a = self.rng
        size = a.uniform(0.3, 1.4, (n, 1)) * expand
        shift = desired + 0.7 * (desired - drift) + a.normal(size=(n, 3)) * 0.024 * size
        angle = (
            corr + 0.50 * (corr - prev[:, 3:6]) + a.normal(size=(n, 3)) * 0.145 * size
        )
        shift[::6] = desired[::6]
        angle[::6] = corr[::6]
        if i < 12:
            shift *= min(1, i / 10)
            angle *= min(1, i / 10)
        spin = (rel.inv() * p.rot[j].inv() * p.target[j]).as_rotvec(degrees=True)[:, 1]
        speed = (
            np.clip((spin + (5 if self.wide else 3)) * 0.065, -0.65, 1.1)
            + a.normal(size=n) * 0.34 * expand
        )
        if i < 80 or i >= 354:
            speed[:] = 0.0
        phase = prev[:, 6]
        bias = prev[:, 7:] * 0.68 + self.std * a.normal(size=(n, 22)) * size
        bias[::6] = 0
        if i < 45:
            bias *= 0.36
        return shift, angle, speed, phase, bias

    def propose(self, k, end, past, prev, expand):
        n = self.n
        t = np.arange(k, end, 3)
        length = len(t)
        idx = np.minimum(599, np.rint(t / 10).astype(int) + 1)
        p = self.plan
        shift, angle, speed, phase, bias = self.aim(k, prev, expand)
        vectors = np.concatenate([shift, angle], axis=1)
        adjust = R.from_rotvec(angle)
        u = np.empty((n, length + 2, 29))
        u[:, :2] = past
        wrist = self.base[np.minimum(idx - 1, 598)]
        for l, (tick, i, v) in enumerate(zip(t, idx, wrist)):
            u[:, l + 2, :3] = v[:3] + shift
            u[:, l + 2, 3:7] = quat(adjust * rot(v))
            if i < 83:
                f = self.pre[tick // 3]
            else:
                f = p.wave[np.floor(phase).astype(int) % 90]
                if i >= 351:
                    f = f + (p.close - f) * np.clip((i - 351) / 13, 0, 1)
                phase = phase + speed * 3
            u[:, l + 2, 7:] = f + bias
        u[:, 2:, 7:] = u[:, 2:, 7:].clip(*self.m.actuator_ctrlrange[:22].T)
        state = np.column_stack((vectors, phase, bias))
        return u, state

    def evaluate(self, k, end, u, state, prev):
        q = self.sim.run(k, end, u)
        idx = np.tile(np.arange(k // 10 + 1, end // 10 + 1), self.n)
        e = errors(self.m, q, self.hand, self.plan, idx, self.points)
        p = self.plan
        j = end // 10
        rel = rot(q[:, -1, 7:]).inv() * rot(q[:, -1])
        c = rot(q[:, -1, 7:]).inv().apply(q[:, -1, :3] - q[:, -1, 7:10]) @ J
        delta = (p.rot[j] * rel).inv() * p.target[j]
        spin = delta.as_rotvec()[:, 1]
        err = delta.magnitude()
        goal = (
            np.array([-0.023, 0.099, 0.079])
            if j > 85
            else np.array([-0.006, 0.1, 0.076])
        )
        ex = np.maximum(0, e - 0.89)
        loss = (
            ex.sum((1, 2)) * 2
            + (ex**2).sum((1, 2)) * 45
            + e.max((1, 2)) * 0.6
            + e.mean((1, 2)) * 0.1
        )
        loss += (
            0.26 * err
            + 0.5 * np.abs(spin)
            + 0.04 * np.linalg.norm(state[:, 7:] / self.std, axis=1)
        )
        loss += np.linalg.norm(c - goal, axis=1) * 7
        loss += np.linalg.norm(
            state[:, :3] - prev[:, :3], axis=1
        ) * 3 + 0.23 * np.linalg.norm(state[:, 3:6] - prev[:, 3:6], axis=1)
        return e, loss + np.maximum(0, e.max((1, 2)) - 0.995) * 500

    def solve(self):
        k = 0
        stage = [self.init]
        trials = {}
        record = []
        while k < self.sim.end:
            end = min(k + 60, self.sim.end)
            st, past, prev = stage[-1]
            retries = trials.get(k, 0)
            trials[k] = retries + 1
            current = []
            for rep in range(4 if self.wide else 6):
                self.sim.restore(st, slice(None))
                u, state = self.propose(
                    k, end, past, prev, 1 + min(1, retries * 0.2) + rep * 0.13
                )
                e, cost = self.evaluate(k, end, u, state, prev)
                current.append((cost, u, state, e, self.sim.save()))
                if (e.max((1, 2)) < 0.997).sum() >= 4:
                    break
            cost, u, state, e = [
                np.concatenate([v[j] for v in current]) for j in range(4)
            ]
            order = np.argsort(cost)
            ok = order[e[order].max((1, 2)) < 0.9997]
            if not len(ok):
                print(
                    "retry",
                    k,
                    retries,
                    "peak",
                    e[order[0]].max(0).round(3),
                    "time",
                    round(time.time() - self.t0, 1),
                )

                back = (
                    min(len(record), 2 + retries, 13)
                    if self.wide
                    else min(len(record), 1 + retries // 3, 6)
                )
                if back:
                    k -= 60 * back
                    del stage[-back:]
                    del record[-back:]
                continue
            # Preserve multiple feasible branches and resample them for the next window.
            keep = np.resize(ok[: min(6, len(ok))], self.n)
            parent = keep % self.n
            snapshots = [
                np.concatenate([v[4][j] for v in current])[keep] for j in range(len(st))
            ]
            stage.append((snapshots, u[keep, -2:], state[keep]))
            record.append((parent, u[keep, 2:]))
            k = end

            if k % 300 == 0:
                print("stage", k, round(time.time() - self.t0, 2))
        z = 0
        cmds = []
        for anc, us in reversed(record):
            cmds.append(us[z])
            z = anc[z]
        return np.vstack(cmds[::-1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    points = np.load(args.spec / "surface_points.npz")["points"][0]
    search = Search(h2r_io.load_task(args.task), args.seed, points)
    np.savez(args.output, start=search.plan.start, u=search.solve())


if __name__ == "__main__":
    main()
