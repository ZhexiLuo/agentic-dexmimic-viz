"""Track a two-hand plan with delayed wrist feedback at 300 Hz."""

import argparse
import hashlib
import socket
from pathlib import Path

import h2r_io
import numpy as np
from h2r_io.client import receive, send, start_request
from scipy.spatial.transform import Rotation

HZ = 300
METHOD = "codex-astra-6.3-dr"


def rotation(q: np.ndarray) -> Rotation:
    return Rotation.from_quat(q[..., 3:7], scalar_first=True)


class Plan:
    def __init__(self, path: Path):
        with np.load(path) as data:
            self.q = data["q"]
            self.u = data["u"]
        rot = rotation(self.q)
        omega = (rot[:-1].inv() * rot[1:]).as_rotvec()
        velocity = np.diff(self.q[:, :3], axis=0)
        self.v = np.vstack([np.zeros(6), np.c_[velocity, omega] * HZ])
        self.a = np.diff(self.v, axis=0, append=self.v[-1:]) * HZ


class Wrist:
    def __init__(self, plan: Plan):
        self.plan = plan
        self.correction = np.zeros_like(plan.v)
        self.delay = 0

    def target(self, i: int, q: np.ndarray, v: np.ndarray) -> list:
        plan = self.plan
        # Estimate whole ticks of observation delay from the initial stationary samples.
        if i <= 10 and np.linalg.norm(v[:6]) < 1e-8:
            self.delay = i
        k = i - self.delay
        j = i + 1
        diff = (rotation(q).inv() * rotation(plan.q[k])).as_rotvec()
        error = np.r_[plan.q[k, :3] - q[:3], diff]
        speed = plan.v[k] - v[:6]
        # Propagate the delayed residual using the intervening feedback accelerations.
        past = self.correction[k:i]
        error += speed * (self.delay / HZ) - np.arange(self.delay, 0, -1) @ past / HZ**2
        speed -= past.sum(axis=0) / HZ
        self.correction[i] = error * [2450, 2450, 2450, 560, 560, 560] + speed * [65, 65, 65, 22, 22, 22]
        acceleration = plan.a[j] + self.correction[i]
        # Invert the nominal wrist springs and dampers to produce pose targets.
        base = plan.q[j, :3] - error[:3]
        xyz = base + (3.25 * acceleration[:3] + 62.4 * (plan.v[j, :3] - speed[:3])) / 300
        angular = (0.208 * acceleration[3:] + 4.07 * (plan.v[j, 3:] - speed[3:])) / 20
        angular /= max(1.0, np.linalg.norm(angular) / 3.10)
        orientation = rotation(plan.q[j]) * Rotation.from_rotvec(-error[3:]) * Rotation.from_rotvec(angular)
        return [*xyz, *orientation.as_quat(scalar_first=True), *plan.u[j]]


def named(names: list, rows: list) -> dict:
    values = [value for row in rows for value in [list(row[:7]), *row[7:]]]
    return dict(zip(names, values, strict=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    paths = [Path(__file__).with_name(side + ".npz") for side in task.hand_sides]
    plans = [Plan(path) for path in paths]
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in [Path(__file__), *paths]))
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        initial = named(names, [plan.q[0] for plan in plans])
        wrists = {ep["episode_id"]: [Wrist(plan) for plan in plans] for ep in hello["episodes"]}
        send(stream, start_request(
            hello, method=METHOD, controller={"sha256": digest.hexdigest()},
            initial_robot={key: initial for key in wrists}, control_dt_s=1 / HZ,
        ))
        while not (frames := receive(stream))["done"]:
            commands = {}
            for frame in frames["episodes"]:
                if frame["done"]:
                    continue
                key, tick = frame["episode_id"], frame["tick"]
                qs = np.array(frame["robot_q"]).reshape(2, 29)
                vs = np.array(frame["robot_dq"]).reshape(2, 28)
                rows = [w.target(tick, q, v) for w, q, v in zip(wrists[key], qs, vs)]
                commands[key] = {"tick": tick, "joint_targets": named(names, rows)}
            send(stream, {"type": "step", "commands": commands})


if __name__ == "__main__":
    main()
