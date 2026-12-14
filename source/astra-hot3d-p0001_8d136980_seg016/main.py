import argparse
import socket
import sys
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path

import numpy as np
from h2r_io.client import receive, send, start_request
from ik import quat, rot
from plan import generate
from scipy.spatial.transform import Rotation as R


class Tracker:
    def __init__(self, plan):
        self.q, self.v, self.cmd = plan
        self.lag = None

    def step(self, tick: int, state: list, vel: list) -> np.ndarray:
        # Estimate delay from the first observed wrist motion.
        obs = np.array(state).reshape(2, 29)
        dq = np.array(vel).reshape(2, 28)
        if self.lag is None and np.linalg.norm(dq[:, :3]) > 1e-5:
            self.lag = max(0, tick - 2)
        j = max(0, tick - (self.lag or 0))
        q, v = self.q[j], self.v[j]
        x = self.cmd[tick + 1].copy()
        x[:, :3] += 6 * (q[:, :3] - obs[:, :3]) + 0.18 * (v[:, :3] - dq[:, :3])
        err = (rot(obs[:, 3:7]).inv() * rot(q[:, 3:7])).as_rotvec()
        extra = 6 * err + 0.18 * (v[:, 3:6] - dq[:, 3:6])
        x[:, 3:7] = quat(rot(x[:, 3:7]) * R.from_rotvec(extra))
        return x


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket")
    parser.add_argument("--task", required=True, type=Path)
    args = parser.parse_args()
    plan = generate(args.task)

    class Pipe:
        def recv(self, count):
            return sys.stdin.buffer.read(count)

        def sendall(self, data):
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()

    with socket.socket(socket.AF_UNIX) if args.socket else nullcontext(Pipe()) as stream:
        if args.socket:
            stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]

        def pack(q):
            return dict(
                zip(names, [item for hand in q for item in [hand[:7].tolist(), *hand[7:].tolist()]])
            )

        trackers = {ep["episode_id"]: Tracker(plan) for ep in hello["episodes"]}
        request = start_request(
            hello,
            method="transfer",
            controller={"plan_sha256": sha256(plan[2].tobytes()).hexdigest()},
            initial_robot={key: pack(plan[0][0]) for key in trackers},
            control_dt_s=hello["dt_s"],
            bodies=["object_target"],
        )
        send(stream, request)
        while True:
            frame = receive(stream)
            if frame.get("type") == "error":
                raise RuntimeError(frame)
            if frame["done"]:
                print([e["reason"] for e in frame["episodes"]], file=sys.stderr)
                break
            commands = {}
            for e in frame["episodes"]:
                if e["done"]:
                    continue
                key, i = e["episode_id"], e["tick"]
                cmd = trackers[key].step(i, e["robot_q"], e["robot_dq"])
                commands[key] = dict(tick=i, joint_targets=pack(cmd))
            send(stream, dict(type="step", commands=commands))


if __name__ == "__main__":
    main()
