"""Local shooting search over smooth force corrections during the handoff."""

import argparse
import multiprocessing as mp
from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from feedback import control
from plan import FINGERS, KEYS, reference, rotation
from scipy.interpolate import CubicSpline


class Shooting:
    def __init__(self, task, plan):
        self.m = mj.MjModel.from_xml_path(str(task.scene_xml))
        self.q, self.cmd, self.ref = plan["q"], plan["cmd"], plan["path"]
        self.xyz = reference(task.demo)
        self.ids = np.stack([KEYS, KEYS + 34])
        self.rot = rotation(self.ref[:, 3:7])
        self.top = rotation(task.demo.part_pose("top")[1])
        self.knots = np.array([131, 139, 145, 151, 160, 170, 180, 187, 195, 204, 213])
        self.data = mj.MjData(self.m)
        self.data.qpos[8:] = self.q[0]
        self.history = np.zeros((len(self.q), 66))
        self.history[0] = self.data.qpos
        self.actions = np.zeros_like(self.cmd)
        self.initial = self.roll(0, 1310, self.cmd)

    def roll(self, start, stop, cmd):
        m, d = self.m, self.data
        delta = np.empty(3)
        for tick in range(start, stop):
            self.history[tick] = d.qpos
            if tick % 2 == 0:
                prev = self.history[max(tick - 4, 0)]
                self.actions[tick] = control(
                    self.q, cmd, self.ref, tick, prev[8:], prev[:7]
                )
            action = self.actions[max(tick - 3, 0) // 2 * 2]
            d.ctrl[:] = action[FINGERS - 8]
            for b, j in ((8, 7), (37, 35)):
                u = action[b - 8 : b - 1]
                mj.mju_subQuat(delta, u[3:], d.qpos[b + 3 : b + 7])
                d.qfrc_applied[j : j + 3] = (
                    300 * (u[:3] - d.qpos[b : b + 3]) - 62.42 * d.qvel[j : j + 3]
                )
                d.qfrc_applied[j + 3 : j + 6] = (
                    20 * delta - 4.07 * d.qvel[j + 3 : j + 6]
                )
            mj.mj_step(m, d)
        return (d.time, d.qpos.copy(), d.qvel.copy(), d.qacc_warmstart.copy())

    def apply(self, x):
        cmd = self.cmd.copy()
        idx = np.arange(1310, 2130)
        offsets = CubicSpline(
            self.knots, np.pad(x, ((1, 1), (0, 0))), bc_type="clamped"
        )(idx / 10)
        for h, b in enumerate([0, 29]):
            cmd[idx, b : b + 3] += offsets[:, 3 * h : 3 * h + 3] * 0.042
        return cmd

    def cost(self, x):
        d = self.data
        d.time, d.qpos[:], d.qvel[:], d.qacc_warmstart[:] = self.initial
        self.roll(1310, 2020, self.apply(x))
        q = self.history[1310:2020:10]
        s = slice(131, 202)
        pos = np.linalg.norm(q[:, :3] - self.ref[s, :3], axis=1) / 0.04
        rot = rotation(q[:, 3:7])
        bottom = (rot * self.rot[s].inv()).magnitude() / 0.48
        from scipy.spatial.transform import Rotation

        top = (
            rot * Rotation.from_euler("z", -q[:, 7:8]) * self.top[s].inv()
        ).magnitude() / 0.48
        joint = abs(q[:, 7] - self.ref[s, 7]) / 0.48
        pts = []
        for row in q:
            d.qpos[:] = row
            mj.mj_kinematics(self.m, d)
            pts.append(d.xpos[self.ids])
        hand = np.linalg.norm(pts - self.xyz[s], axis=3)
        errors = np.column_stack(
            (
                pos,
                bottom,
                top,
                joint,
                hand.mean(2) / 0.04,
                hand[:, :, 4::4].mean(2) / 0.03,
            )
        )
        worst = errors.max(1)
        return (
            np.mean(worst + 0.7 * np.maximum(worst - 1, 0))
            + 0.12 * worst.max()
            + 0.004 * np.mean(x * x)
        )


def objective(x):
    return search.cost(x)


def optimize(task: Path, plan: Path, output: Path) -> None:
    global search
    data = dict(np.load(plan))
    search = Shooting(h2r_io.load_task(task), data)
    rng = np.random.default_rng(42)
    mean = np.zeros((9, 6))
    best = mean.copy()
    value = objective(mean)
    print("initial", value, flush=True)
    with mp.get_context("fork").Pool(8) as pool:
        for i in range(12):
            samples = mean + rng.normal(size=(24, 9, 6)) * 0.85 * 0.9**i
            samples[0] = mean
            samples[1:6] += best - mean
            costs = np.array(pool.map(objective, samples))
            elite = costs.argsort()[:5]
            mean = samples[elite].mean(0)
            if costs.min() < value:
                best = samples[elite[0]].copy()
                value = costs.min()
                np.savez(
                    output,
                    q=data["q"],
                    cmd=search.apply(best),
                    path=data["path"],
                    offsets=best,
                )
            print(i, value, costs.mean(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    optimize(args.task, args.plan, args.output)
