import argparse
import hashlib
import socket
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from h2r_io.client import receive, send, start_request
from kinematics import quat, rot
from scipy.spatial.transform import Rotation as Rot


def named(names: list, q: np.ndarray) -> dict:
    values = []
    for hand in q.reshape(2, 29).tolist():
        values.extend([hand[:7], *hand[7:]])
    return dict(zip(names, values))


class Controller:
    def __init__(self, plan: dict):
        self.q = plan["q"][:, 7:].reshape(-1, 2, 29)
        self.v = plan["vel"][:, 6:].reshape(-1, 2, 28)
        self.u = plan["u"]
        self.lag = None

    def command(self, frame: dict) -> np.ndarray:
        k = frame["tick"]
        pos = np.asarray(frame["robot_q"]).reshape(2, 29)
        vel = np.asarray(frame["robot_dq"]).reshape(2, 28)
        # The first observed wrist motion estimates the fixed sensor delay in physics ticks.
        if self.lag is None and np.linalg.norm(vel[:, :6]) > 1.0e-6:
            self.lag = k - 1
        j = max(0, k - (self.lag or 0))
        i = k + 1
        dp = self.q[j, :, :3] - pos[:, :3]
        dr = (rot(pos[:, 3:7]).inv() * rot(self.q[j, :, 3:7])).as_rotvec()
        dv = self.v[j, :, :6] - vel[:, :6]
        xyz = self.u[i, :, :3] + 7 * dp + 0.10 * dv[:, :3]
        turn = self.u[i, :, 3:6] + 6 * dr + 0.09 * dv[:, 3:]
        turn *= np.minimum(1, 3.05 / np.maximum(0.001, np.linalg.norm(turn, axis=1, keepdims=True)))
        r = rot(self.q[i, :, 3:7]) * Rot.from_rotvec(turn)
        return np.c_[xyz, quat(r), self.u[i, :, 6:]]


class Pipe:
    def recv(self, n: int) -> bytes:
        return sys.stdin.buffer.read(n)

    def sendall(self, data: bytes) -> None:
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket")
    args = parser.parse_args()
    path = Path(__file__).with_name("plan.npz")
    plan = dict(np.load(path))
    with socket.socket(socket.AF_UNIX) if args.socket else nullcontext(Pipe()) as stream:
        if args.socket:
            stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        policies = {e["episode_id"]: Controller(plan) for e in hello["episodes"]}
        initial = named(names, plan["q"][0, 7:])
        send(
            stream,
            start_request(
                hello,
                method="transfer",
                controller={"sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
                initial_robot={key: initial for key in policies},
                control_dt_s=hello["dt_s"],
                bodies=["object_target"],
            ),
        )
        frames = receive(stream)
        while not frames["done"]:
            commands = {}
            for f in frames["episodes"]:
                if not f["done"]:
                    key = f["episode_id"]
                    targets = policies[key].command(f)
                    commands[key] = {"tick": f["tick"], "joint_targets": named(names, targets)}
            send(stream, {"type": "step", "commands": commands})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(
                f["seed"],
                f["tick"],
                f.get("reason"),
                f.get("detail"),
                policies[f["episode_id"]].lag,
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()
