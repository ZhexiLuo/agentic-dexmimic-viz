import argparse
from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np

from grasp import adjust
from main import Controller
from plan import MANO, SIDES, build, keypoints, rotation


class Preview:
    def __init__(self, task, base):
        self.task = task
        self.base = base
        self.model = mj.MjModel.from_xml_path(str(task.scene_xml))
        self.ids = np.array([keypoints(self.model, s) for s in SIDES])
        self.goal = np.stack([task.demo.hands[s].joints_m[:, MANO] for s in SIDES], axis=1)
        self.p, q = task.demo.part_pose("bottom")
        self.rot = rotation(q)
        self.hinge = task.demo.arrays["joint_hinge_rad"]

    def rollout(self, params, end):
        m = self.model
        sim = mj.MjData(m)
        path = adjust(self.task, self.base, params)
        ctrl = Controller(self.task, path, m)
        k0 = 240
        q = sim.qpos[8:].reshape(2, 29)
        v = sim.qvel[7:].reshape(2, 28)
        forces = sim.qfrc_applied[7:].reshape(2, 28)
        q[:] = ctrl.pose[k0]
        v[:] = ctrl.vel[k0]
        v[:, 3:6] = rotation(q[:, 3:7]).inv().apply(v[:, 3:6])
        stats = []
        for k in range(k0, end * 10):
            rot = rotation(q[:, 3:7])
            err = ctrl.pose[k, :, :3] - q[:, :3]
            rel = (rot.inv() * rotation(ctrl.pose[k, :, 3:7])).as_rotvec()
            forces[:, :3] = 1800 * err + 300 * ctrl.feed[k, :, :3] + 27 * ctrl.vel[k, :, :3] - 89.42 * v[:, :3]
            forces[:, 3:6] = (120 * rel + rot.inv().apply(20 * ctrl.feed[k, :, 3:] + 1.8 * ctrl.vel[k, :, 3:6])
                              - 5.87 * v[:, 3:6])
            sim.ctrl[:] = ctrl.fingers[k].ravel()
            mj.mj_step(m, sim)
            if k % 10 == 0:
                i = k // 10
                dist = np.linalg.norm(sim.xpos[self.ids] - self.goal[i], axis=2) * 1000
                dp = self.rot[i].inv().apply(sim.xpos[1] - self.p[i]) * 1000
                dr = (self.rot[i].inv() * rotation(sim.xquat[1])).as_rotvec()
                center = dp + np.cross(dr, [-70, -23, -45])
                stats.append(np.r_[dist.mean(1), dist[:, 4::4].mean(1), center, np.degrees(dr),
                                   np.degrees(sim.qpos[7] - self.hinge[i])])
                if np.linalg.norm(center) > 110:
                    break
        return np.array(stats)

    def loss(self, x, end):
        y = self.rollout(x, end)
        hand = np.maximum(y[:, :4] - [35, 35, 25, 25], 0)
        obj = np.linalg.norm(y[:, 4:] * [1, 1, 1, 1.4, 1.4, 1.4, 1], axis=1)
        loss = np.minimum(130, obj) + 2 * hand.sum(1)
        return (loss.sum() + 140 * (end - 24 - len(y)) + 8 * hand.max()) / (end - 24)


def optimize(preview, output):
    rng = np.random.default_rng(742)
    mean = np.array([[-9, 0, 5, 0, 1, 4, 4, 5, 10, 8],
                     [-15, 0, 8, 3, 3, 10, 6, 8, 10, 8],
                     [-6, 8, 3, 0, 3, 7, 7, 7, 8, 8],
                     [0, 8, 0, 0, 0, 0, 3, 0, 3, 0]], float).ravel()
    scale = np.tile([8, 7, 10, 7, 8, 10, 12, 12, 15, 14], 4)
    best = mean
    for iteration in range(22):
        end = min(87, 65 + iteration * 2)
        pop = mean + rng.normal(size=(18, len(mean))) * scale * (.945 ** iteration)
        pop[0], pop[1] = mean, best
        scores = np.array([preview.loss(x, end) for x in pop])
        elite = pop[scores.argsort()[:5]]
        mean = np.average(elite, axis=0, weights=[4, 3, 2, 1, 1])
        best = elite[0]
        print(iteration, end, scores.min(), scores.mean(), best.round(1))
        np.save(output, best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    optimize(Preview(task, build(task)), args.output)
