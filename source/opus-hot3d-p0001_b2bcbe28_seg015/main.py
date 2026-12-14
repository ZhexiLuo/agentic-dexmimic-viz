"""Post-hoc evaluation of the interrupted run's default bimanual pinch plan."""

import argparse
import socket
from pathlib import Path

import h2r_io
import numpy as np
from h2r_io.client import receive, send, start_request

from build import build
from localsim import SIDES, LocalSim
from plan import Plan


def make_plan(task, sim: LocalSim) -> Plan:
    with np.load(Path(__file__).with_name("kin.npz")) as kin:
        positions, rotations, fingers = build(task, sim, kin)
    masses = {s: float(sim.m.body_subtreemass[sim.carriage[s]]) for s in SIDES}
    inertias = {s: 0.2 + 0.004 for s in SIDES}
    return Plan(np.asarray(task.demo.time_s), positions, rotations, fingers,
                task.robot.semantics["pose_servos"], masses, inertias)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    sim = LocalSim(task)
    plan = make_plan(task, sim)
    initial = plan.targets(-1.0)
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        send(stream, start_request(
            hello,
            method="opus-posthoc",
            controller={"checkpoint": "kin.npz", "plan": "build.DEFAULT"},
            initial_robot={e["episode_id"]: initial for e in hello["episodes"]},
            control_dt_s=sim.control_dt,
        ))
        while not (frames := receive(stream))["done"]:
            commands = {
                frame["episode_id"]: {
                    "tick": frame["tick"],
                    "joint_targets": plan.targets(frame["time_s"]),
                }
                for frame in frames["episodes"] if not frame["done"]
            }
            send(stream, {"type": "step", "commands": commands})
        for frame in frames["episodes"]:
            print(frame["seed"], frame["tick"], frame["reason"])


if __name__ == "__main__":
    main()
