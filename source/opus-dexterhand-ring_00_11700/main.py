"""h2r-bench controller for DexterHand Ring_00_11700 on vw_free_sharpa_wave (left hand only).

Usage:
  python main.py --task <task dir> --socket /tmp/h2r_x.sock --method <method id>

Offline: keypoint IK retarget of the reference hand (plan.py / handik.py).
Online:  streams the planned wrist pose and finger targets at 30 Hz, interpolated on the
reference clock; the unused right hand is parked still, away from the scene.
"""
import argparse
import hashlib
import json
import os
import socket
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import h2r_io  # noqa: E402
from h2r_io.client import receive, send, start_request  # noqa: E402

import plan as planner  # noqa: E402

CONTROL_DT = 1.0 / 30.0
RIGHT_PARK = [0.0, 0.6, 1.2, 1.0, 0.0, 0.0, 0.0]  # off the table, far from the ring and the left hand


def source_sha256():
    h = hashlib.sha256()
    for name in sorted(os.listdir(HERE)):
        if name.endswith(".py"):
            with open(os.path.join(HERE, name), "rb") as f:
                h.update(name.encode() + f.read())
    return h.hexdigest()


class Controller:
    def __init__(self, task, joint_names):
        self.p = planner.build(task)
        self.hand = self.p["hand"]
        self.names = joint_names
        self.T = len(self.p["q"])
        self.time = np.asarray(task.demo.time_s, dtype=float)

    def targets_at(self, t_s):
        """Plan targets at time t_s (linear interpolation, slerp-free nlerp of nearby quaternions)."""
        t = np.clip(t_s, self.time[0], self.time[-1])
        i = int(np.clip(np.searchsorted(self.time, t) - 1, 0, self.T - 2))
        a = (t - self.time[i]) / (self.time[i + 1] - self.time[i])
        a = float(np.clip(a, 0.0, 1.0))
        q = (1 - a) * self.p["q"][i] + a * self.p["q"][i + 1]
        pos = (1 - a) * self.p["pos"][i] + a * self.p["pos"][i + 1]
        q0, q1 = self.p["quat"][i], self.p["quat"][i + 1]
        if np.dot(q0, q1) < 0:
            q1 = -q1
        quat = (1 - a) * q0 + a * q1
        quat = quat / np.linalg.norm(quat)
        out = {"left_wrist_joint": [float(x) for x in pos] + [float(x) for x in quat],
               "right_wrist_joint": list(RIGHT_PARK)}
        for n, v in zip(self.hand.joint_names, q):
            out[n] = float(v)
        for n in self.names:
            if n not in out:
                out[n] = 0.0
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--method", default="ik-twist-gait")
    args = ap.parse_args()

    task = h2r_io.load_task(args.task)
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        ctrl = Controller(task, hello["joint_names"])
        init = ctrl.targets_at(0.0)
        start = start_request(hello, method=args.method,
                              controller={"name": "ik-twist-gait/main.py", "sha256": source_sha256()},
                              initial_robot={e["episode_id"]: init for e in hello["episodes"]},
                              control_dt_s=CONTROL_DT)
        send(stream, start)
        frames = receive(stream)
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                # Target for the end of this control period.
                cmds[f["episode_id"]] = {"tick": f["tick"],
                                         "joint_targets": ctrl.targets_at(f["time_s"] + CONTROL_DT)}
            send(stream, {"type": "step", "commands": cmds})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(json.dumps({"episode": f["episode_id"], "seed": f["seed"], "reason": f.get("reason"),
                              "tick": f["tick"]}))


if __name__ == "__main__":
    main()
