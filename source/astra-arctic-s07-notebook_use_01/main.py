import argparse
import hashlib
from pathlib import Path
import socket

import h2r_io
from h2r_io.client import receive, send, start_request
import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from grasp import adjust
from plan import build, quat, rotation


class Controller:
    def __init__(self, task, path: np.ndarray, model=None):
        if model is None:
            model = mj.MjModel.from_xml_path(str(task.scene_xml))
        self.dt = model.opt.timestep
        self.pose = CubicSpline(task.demo.time_s, path)(np.arange(len(task.demo.time_s) * 10 - 9) * self.dt)
        self.pose[:, :, 3:7] /= np.linalg.norm(self.pose[:, :, 3:7], axis=-1, keepdims=True)
        self.vel = np.gradient(self.pose[:, :, np.r_[0:3, 4:29]], self.dt, axis=0)
        for i in range(2):
            rot = rotation(self.pose[:, i, 3:7])
            self.vel[1:-1, i, 3:6] = (rot[2:] * rot[:-2].inv()).as_rotvec() / (2 * self.dt)
        self.vel[[0, -1]] = 0
        accel = np.gradient(self.vel, self.dt, axis=0)
        self.feed = self.vel[:, :, :6] * np.array([.208] * 3 + [.203] * 3)
        self.feed += accel[:, :, :6] * np.array([.0108] * 3 + [.0102] * 3)
        lead = -model.actuator_biasprm[:, 2] / model.actuator_gainprm[:, 0]
        self.fingers = self.pose[:, :, 7:] + lead.reshape(2, 22) * self.vel[:, :, 6:]
        self.lag = {}

    def command(self, f: dict) -> np.ndarray:
        tick = f["tick"]
        state = np.reshape(f["robot_q"], (2, 29))
        rate = np.reshape(f["robot_dq"], (2, 28))
        uid = f["episode_id"]
        if uid not in self.lag and np.linalg.norm(rate[:, :3]) > 1e-5:
            self.lag[uid] = min(10, tick - 1)
        old = max(0, tick - self.lag.get(uid, 5))
        k = min(len(self.pose) - 1, tick + 2)
        cmd = self.pose[k].copy()
        err = self.pose[old, :, :3] - state[:, :3]
        angular = (rotation(self.pose[old, :, 3:7]) * rotation(state[:, 3:7]).inv()).as_rotvec()
        corr = 5.0 * np.column_stack((err, angular))
        rate[:, 3:6] = rotation(state[:, 3:7]).apply(rate[:, 3:6])
        corr += .09 * (self.vel[old, :, :6] - rate[:, :6])
        extra = self.feed[k] + corr
        cmd[:, :3] += extra[:, :3]
        axis = extra[:, 3:]
        axis /= np.maximum(1, np.linalg.norm(axis, axis=1, keepdims=True) / 2.98)
        cmd[:, 3:7] = quat(Rotation.from_rotvec(axis) * rotation(cmd[:, 3:7]))
        cmd[:, 7:] = self.fingers[k]
        return cmd


def named(names: list[str], q: np.ndarray) -> dict:
    return dict(zip(names, [value for wrist in q.tolist() for value in (wrist[:7], *wrist[7:])]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    params = np.load(Path(__file__).with_name("grip.npy"))
    path = adjust(task, build(task), params)
    policy = Controller(task, path)
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        initial = named(names, path[0])
        send(stream, start_request(
            hello, method="notebook-ik", controller={"plan_sha256": hashlib.sha256(path.tobytes()).hexdigest()},
            control_dt_s=policy.dt, initial_robot={e["episode_id"]: initial for e in hello["episodes"]}))
        while True:
            frames = receive(stream)
            if frames["done"]:
                break
            commands = {f["episode_id"]: {"tick": f["tick"], "joint_targets": named(names, policy.command(f))}
                        for f in frames["episodes"] if not f["done"]}
            send(stream, {"type": "step", "commands": commands})
        print(policy.lag, frames["episodes"])


if __name__ == "__main__":
    main()
