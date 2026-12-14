"""h2r-bench controller client: object-aware keypoint retargeting + feed-forward wrist servo inversion.

    python main.py --socket /tmp/h2r_x.sock --task <task dir> [--method NAME] [--params params.json]

Builds the plan (per-frame collision-aware IK of both Sharpa Wave hands to the MANO-21 reference) before
connecting, then serves every episode of the evaluation in lockstep over the benchmark socket protocol.
"""
import argparse
import hashlib
import json
import os
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import h2r_io  # noqa: E402
from h2r_io.client import send, receive  # noqa: E402

import plan as PL  # noqa: E402
import controller as C  # noqa: E402

PROTOCOL = "h2r-evaluation-v2"
METHOD = "kp-ik-ffservo"


def source_sha256():
    h = hashlib.sha256()
    for name in sorted(os.listdir(HERE)):
        if name.endswith(".py") or name == "params.json":
            with open(os.path.join(HERE, name), "rb") as f:
                h.update(name.encode() + f.read())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--socket", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--method", default=METHOD)
    ap.add_argument("--params", default=os.path.join(HERE, "params.json"))
    args = ap.parse_args()

    with open(args.params) as f:
        params = json.load(f)
    task = h2r_io.load_task(args.task)
    sem = task.robot.semantics
    t0 = time.time()
    plan = PL.build_plan(task, params)
    print(f"plan built in {time.time() - t0:.1f}s", flush=True)

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        if hello.get("protocol") != PROTOCOL:
            raise RuntimeError(f"Unsupported protocol {hello.get('protocol')}")
        names, units = hello["joint_names"], hello["joint_units"]
        servos = sem["pose_servos"]
        ctrls = {e["episode_id"]: C.Controller(plan, names, units, servos, params) for e in hello["episodes"]}
        every = int(params.get("every", 3))
        control_dt = every * float(hello["dt_s"])
        init = {eid: c.initial() for eid, c in ctrls.items()}
        # Unused joints (none for a bimanual task) keep 0 inside their range.
        for eid, pose in init.items():
            for n, rng, lim, u in zip(names, hello["ctrl_range"], hello["ctrl_limited"], units):
                if n not in pose:
                    pose[n] = min(max(0.0, rng[0]), rng[1]) if lim else 0.0
        send(stream, {
            "type": "start", "task_id": hello["task_id"],
            "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": args.method,
                        "controller": {"name": "kp-ik-ffservo/main.py", "source_sha256": source_sha256(),
                                       "params": {k: v for k, v in params.items() if not k.startswith("_")}}},
            "requirements": {"bodies": sorted({v["object_body"] for v in plan.values() if v.get("object_body")} & set(hello["observation"]["bodies"])), "contacts": False, "control_dt_s": control_dt},
            "initial_robot": init,
        })
        frames = receive(stream)
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                tg = ctrls[f["episode_id"]].targets(f)
                for n, rng, lim, u in zip(names, hello["ctrl_range"], hello["ctrl_limited"], units):
                    if n not in tg:
                        tg[n] = init[f["episode_id"]][n]
                cmds[f["episode_id"]] = {"tick": f["tick"], "joint_targets": tg}
            send(stream, {"type": "step", "commands": cmds})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} (seed {f['seed']}): {f.get('reason')} at tick {f['tick']}", flush=True)


if __name__ == "__main__":
    main()
