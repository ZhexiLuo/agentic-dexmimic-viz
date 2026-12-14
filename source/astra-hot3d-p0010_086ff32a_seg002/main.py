import argparse
import hashlib
import socket
import tempfile
from pathlib import Path

import h2r_io
import numpy as np
from control import Controller, Dynamics, compile_predictor
from h2r_io.client import receive, send, start_request
from observer import Observer
from plan import plan

STAGES = {8: 21, 103: 57, 180: 217}


class Policy:
    def __init__(self, dynamics, initial, plans):
        self.observer = Observer(dynamics, initial)
        self.plans = plans
        self.stage = -1

    def step(self, episode):
        self.observer.add(episode)
        frame, tick = divmod(episode["tick"], 10)
        if tick == 0:
            self.action = self.optimize(frame)
        return self.action[tick]

    def optimize(self, frame):
        dyn = self.observer.sys
        start = frame * 10 + 1
        if frame in STAGES:
            self.stage += 1
            self.controller = Controller(dyn, self.plans[self.stage], STAGES[frame])
        if self.stage < 0:
            return self.plans[0][start : start + 10]
        state = self.observer.now()
        error = np.linalg.norm(state[:3] - dyn.goal[frame, :3])
        if frame % 10 == 0:
            print(frame, round(error * 1000, 2), flush=True)
        if error > 0.15:
            return self.plans[self.stage][start : start + 10]
        count = 18 if frame < 35 else 36 if frame < 103 else 44
        return self.controller.act(state, frame, count, 3 if 180 <= frame < 211 else 2)


def serve(stream, dyn, initial, plans):
    hello = receive(stream)

    def targets(q):
        row = q.tolist()
        return dict(
            zip(hello["joint_names"], [row[:7], *row[7:29], row[29:36], *row[36:]])
        )

    info = {"plan_sha256": hashlib.sha256(np.stack(plans).tobytes()).hexdigest()}
    policies = {e["episode_id"]: Policy(dyn, initial, plans) for e in hello["episodes"]}
    send(
        stream,
        start_request(
            hello,
            method="astra",
            controller=info,
            control_dt_s=hello["dt_s"],
            initial_robot={key: targets(initial) for key in policies},
            bodies=["object_target"],
        ),
    )
    while not (batch := receive(stream))["done"]:
        messages = {}
        for e in batch["episodes"]:
            if e["done"]:
                continue
            key = e["episode_id"]
            row = policies[key].step(e)
            messages[key] = {"tick": e["tick"], "joint_targets": targets(row)}
        send(stream, {"type": "step", "commands": messages})
    for e in batch["episodes"]:
        print(e["seed"], e["tick"], e["reason"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    parser.add_argument("--task", required=True)
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    initial, plans = plan(task, len(STAGES))
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as out:
        lib = compile_predictor(Path(out) / "predict.so")
    dyn = Dynamics(task, lib, 8)
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        serve(stream, dyn, initial, plans)


if __name__ == "__main__":
    main()
