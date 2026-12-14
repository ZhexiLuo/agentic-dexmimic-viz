import argparse
import hashlib
import socket
from pathlib import Path

import numpy as np
from h2r_io.client import receive, send, start_request
from plan import quat, rotation, smooth
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as R


def prepare(path):
    x = path.copy()
    x[:, 3:7] = quat(rotation(x[:, 3:7]))
    x[1:, 3:7] *= np.cumprod(np.sign((x[:-1, 3:7] * x[1:, 3:7]).sum(1)))[:, None]
    t = np.arange((len(path) - 1) * 10 + 1) * 0.1
    x = CubicSpline(np.arange(len(path)), smooth(x, 1.15))(t)
    r = rotation(x[:, 3:7])
    x[:, 3:7] = quat(r)
    vel = np.gradient(x, 1 / 300, axis=0)
    w = (r[1:] * r[:-1].inv()).as_rotvec() * 300
    w = np.vstack((w, w[-1]))
    w = (w + np.roll(w, 1, axis=0)) * 0.5
    acc = np.gradient(vel, 1 / 300, axis=0)
    u = x.copy()
    u[:, :3] += 0.2081 * vel[:, :3] + 0.01082 * acc[:, :3]
    u[:, 3:6] = 0.2034 * w + 0.01045 * np.gradient(w, 1 / 300, axis=0)
    u[:, 7:] += 0.044 * vel[:, 7:] + 0.0007 * acc[:, 7:]
    return x, np.column_stack([vel[:, :3], w]), u


def targets(names, q):
    ans = {}
    for side, hand in enumerate(q):
        keys = names[23 * side : 23 * (side + 1)]
        ans[keys[0]] = hand[:7].tolist()
        ans.update(zip(keys[1:], hand[7:].tolist()))
    return ans


class Control:
    def __init__(self, plan):
        self.x, self.v, self.u = plan
        self.delay = None

    def step(self, f):
        tick = f["tick"]
        q = np.array(f["robot_q"]).reshape(2, 29)
        dq = np.array(f["robot_dq"]).reshape(2, 28)
        if self.delay is None and np.linalg.norm(dq[:, :3]) > 1e-5:
            self.delay = min(10, tick - 1)
        i = max(0, tick - (self.delay or 0))
        j = min(len(self.u) - 1, tick + 3)
        x, v = self.x[i], self.v[i]
        r = rotation(q[:, 3:7])
        u = self.u[j].copy()
        u[:, :3] += 6 * (x[:, :3] - q[:, :3]) + 0.20 * (v[:, :3] - dq[:, :3])
        a = (
            u[:, 3:6]
            + 4 * (rotation(x[:, 3:7]) * r.inv()).as_rotvec()
            + 0.15 * (v[:, 3:] - r.apply(dq[:, 3:6]))
        )
        a *= np.minimum(1, 3.13 / (1e-10 + np.linalg.norm(a, axis=1)))[:, None]
        u[:, 3:7] = quat(R.from_rotvec(a) * rotation(self.x[j, :, 3:7]))
        return u


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    file = Path(__file__).with_name("plan.npy")
    path = np.load(file)
    plan = tuple(
        np.stack(items, axis=1)
        for items in zip(*(prepare(x) for x in path.transpose(1, 0, 2)))
    )
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        policies = {e["episode_id"]: Control(plan) for e in hello["episodes"]}
        pose = targets(names, plan[0][0])
        send(
            stream,
            start_request(
                hello,
                method="phone-ik",
                controller={"sha256": hashlib.sha256(file.read_bytes()).hexdigest()},
                initial_robot={e: pose for e in policies},
                control_dt_s=hello["dt_s"],
            ),
        )
        while True:
            frames = receive(stream)
            if frames["done"]:
                for f in frames["episodes"]:
                    print(
                        f["seed"],
                        f["tick"],
                        f["reason"],
                        policies[f["episode_id"]].delay,
                    )
                break
            commands = {}
            for f in frames["episodes"]:
                if not f["done"]:
                    e = f["episode_id"]
                    commands[e] = {
                        "tick": f["tick"],
                        "joint_targets": targets(names, policies[e].step(f)),
                    }
            send(stream, {"type": "step", "commands": commands})


if __name__ == "__main__":
    main()
