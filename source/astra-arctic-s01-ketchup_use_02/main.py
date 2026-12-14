import argparse
import hashlib
import socket

import numpy as np
from h2r_io.client import receive, send, start_request
from plan import ROOT, quat, rot
from scipy.spatial.transform import Rotation as R


def named(names, pose):
    values = []
    for hand in pose.tolist():
        values.append(hand[:7])
        values.extend(hand[7:])
    return dict(zip(names, values))


class Controller:
    def __init__(self, q, u):
        self.q = q
        self.u = u

    def step(self, e: dict) -> np.ndarray:
        k = e["tick"]
        i = max(0, k - 5)
        ref = self.q[i]
        cur = np.array(e["robot_q"]).reshape(2, 29)
        u = self.u[min(k + 2, len(self.u) - 1)].copy()
        u[:, :3] += 3.5 * (ref[:, :3] - cur[:, :3])
        delta = (rot(ref[:, 3:7]) * rot(cur[:, 3:7]).inv()).as_rotvec()
        u[:, 3:7] = quat(R.from_rotvec(delta * 2.25) * rot(u[:, 3:7]))
        return u


def run(stream: socket.socket) -> None:
    hello = receive(stream)
    names = hello["joint_names"]
    path = ROOT / "plan.npz"
    plan = np.load(path)
    q, u = plan["q"], plan["u"]
    policies = {e["episode_id"]: Controller(q, u) for e in hello["episodes"]}
    initial = {i: named(names, q[0]) for i in policies}
    send(
        stream,
        start_request(
            hello,
            method="astra",
            controller={"sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
            initial_robot=initial,
            control_dt_s=hello["dt_s"],
            bodies=["object_bottom"],
        ),
    )
    while True:
        frame = receive(stream)
        if frame["done"]:
            print(frame)
            break
        commands = {}
        for e in frame["episodes"]:
            if not e["done"]:
                i = e["episode_id"]
                commands[i] = {"tick": e["tick"], "joint_targets": named(names, policies[i].step(e))}
        send(stream, {"type": "step", "commands": commands})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket")
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(parser.parse_args().socket)
        run(stream)
