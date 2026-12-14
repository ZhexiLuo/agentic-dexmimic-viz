import argparse
import time
import xml.etree.ElementTree as ET

import h2r_io
import mujoco as mj
import numpy as np
from grasp import Rotation, quat, rotation, solve, wrist_frame
from mujoco.rollout import Rollout
from scipy.interpolate import interp1d


def fixed_hand(task, roll):
    root = ET.parse(task.scene_xml).getroot()
    for node in list(root):
        for child in list(node):
            if "right_" in str(child.attrib) or child.tag == "key":
                node.remove(child)
    hand = root.find(".//body[@name='left_wrist_carriage']")
    hand.remove(hand.find("joint"))
    hand.set("pos", "0 0 1.1")
    r = wrist_frame([1, 0, 0, 0]) * Rotation.from_euler("y", roll)
    hand.set("quat", " ".join(map(str, quat(r))))
    sensors = ET.SubElement(root, "sensor")
    for finger in ("thumb", "index", "middle", "ring", "pinky"):
        ET.SubElement(
            sensors,
            "framepos",
            objtype="body",
            objname=f"left_{finger}_fingertip",
            reftype="body",
            refname="left_wrist_carriage",
        )
    spec = mj.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    spec.modelfiledir = str(task.scene_xml.parent) + "/"
    return spec.compile()


class Search:
    def __init__(self, task, roll=-0.34, threads=6):
        self.m = fixed_hand(task, roll)
        self.pool = Rollout(nthread=threads)
        self.data = [mj.MjData(self.m) for _ in range(threads)]
        grip = solve(task)
        self.low, self.high = self.m.actuator_ctrlrange.T
        self.hold = grip[3:] + np.array(
            [0.01, 0.024, 0.06, 0, 0.07]
            + [0.08, 0, 0.12, 0.13] * 3
            + [0, 0.08, 0, 0.12, 0.13]
        )
        self.base = wrist_frame([1, 0, 0, 0]) * Rotation.from_euler("y", roll)
        self.start = self.base * wrist_frame([1, 0, 0, 0]).inv()
        state = np.r_[
            0,
            self.base.apply(grip[:3] * 0.001) + [0, 0, 1.1],
            quat(self.start),
            grip[3:],
            np.zeros(self.m.nv),
        ]
        self.initial = self.sim(state, np.tile(self.hold, (1, 90, 1)))[:, -1]
        self.center = self.pose(self.initial)[0, :3]
        print("setup", self.m.nq, self.m.nv, self.center, self.pose(self.initial))

    def sim(self, state, actions):
        return self.pool.rollout(self.m, self.data, state, actions)[0]

    def pose(self, state):
        v = state.reshape(-1, state.shape[-1])
        pos = self.base.inv().apply(v[:, 1:4] - [0, 0, 1.1]) * 1000
        a = (
            self.base.inv() * rotation(v[:, 4:8]) * self.start.inv() * self.base
        ).as_matrix()
        ang = np.arctan2(a[:, 0, 2], a[:, 2, 2])
        return np.c_[pos, a[:, [0, 2], 1] * 57.3, np.rad2deg(ang)].reshape(
            *state.shape[:-1], 6
        )

    def control(self, u, steps=180):
        n, k, _ = u.shape
        delta = np.zeros((n, k + 2, 22))
        delta[:, 1:-1, :5] = u[:, :, :5] * [0.21, 0.21, 0.45, 0.20, 0.55]
        for f, j in enumerate([5, 9, 13, 18]):
            delta[:, 1:-1, [j, j + 2, j + 3]] = (
                u[:, :, 5:8] + u[:, :, 8:11] * (f % 2 - 0.5)
            ) * [0.34, 0.58, 0.59]
        t = np.linspace(0, steps, k + 2)
        return np.clip(
            self.hold + interp1d(t, delta, axis=1)(np.arange(steps)),
            self.low,
            self.high,
        )

    def score(self, u, direction):
        seq = self.control(u)
        state = self.sim(
            self.initial,
            np.concatenate([seq, np.tile(self.hold, (len(u), 60, 1))], axis=1),
        )
        poses = self.pose(state[:, 9::10])
        angle = np.rad2deg(np.unwrap(np.deg2rad(poses[:, :, 5]), axis=1))
        target = np.clip((np.arange(24) - 1) / 16, 0, 1) * direction * 120
        err = np.abs(angle - target)
        dist = np.linalg.norm(poses[:, :, :3] - self.center, axis=2)
        tilt = np.linalg.norm(poses[:, :, 3:5], axis=2)
        cost = (
            (err + 0.9 * dist + tilt).mean(1)
            + 0.7 * err[:, -1]
            + 1.4 * dist[:, -1]
            + 1.5 * tilt[:, -1]
        )
        return cost + np.mean(u**2, axis=(1, 2)), poses

    def optimize(self, direction, path, generations=95):
        rng = np.random.default_rng(33 + direction)
        mean = np.zeros(55)
        cov = np.eye(55)
        best = np.inf
        start = time.time()
        for i in range(generations):
            samples = rng.multivariate_normal(mean, cov, 96)
            sampled = samples.reshape(-1, 5, 11)
            loss, poses = self.score(sampled, direction)
            order = loss.argsort()
            elite = samples[order[:14]]
            mean = elite.mean(0)
            cov = 0.65 * cov + 0.35 * np.cov(elite.T) + np.eye(len(mean)) * 0.001
            j = order[0]
            print(
                i,
                round(time.time() - start, 2),
                loss[j].round(2),
                np.median(loss).round(1),
                poses[j, -1].round(1),
            )
            if loss[j] < best:
                best = loss[j]
                np.savez(
                    path,
                    u=sampled[j],
                    ctrl=self.control(sampled[j : j + 1])[0],
                    poses=poses[j],
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    parser.add_argument("direction", type=int)
    parser.add_argument("output")
    args = parser.parse_args()
    Search(h2r_io.load_task(args.task)).optimize(args.direction, args.output)
