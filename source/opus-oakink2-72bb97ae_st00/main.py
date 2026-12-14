"""h2r-bench controller: keypoint-IK retargeting plan tracked open loop, with a grasp-closure finger bias.

    python main.py --task <task dir> --socket /tmp/h2r_x.sock --method <method>
"""
import argparse
import hashlib
import json
import socket
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import h2r_io  # noqa: E402
from h2r_io.client import receive, send, start_request  # noqa: E402
from controller import build_plan, Tracker  # noqa: E402

PARAMS = json.loads((HERE / "params.json").read_text())


def source_sha256():
    h = hashlib.sha256()
    for name in ("ik.py", "controller.py", "main.py", "params.json"):
        h.update((HERE / name).read_bytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--method", default="kpik-grip")
    ap.add_argument("--params", help="JSON overrides of params.json")
    args = ap.parse_args()
    params = dict(PARAMS)
    if args.params:
        params.update(json.loads(args.params))
    task = h2r_io.load_task(args.task)
    plan = build_plan(task, params)
    for side, h in plan["hands"].items():
        print(f"[plan] {side}: IK keypoint err mean {h['kp_err'].mean():.4f} m, tip {h['tip_err'].mean():.4f} m",
              flush=True)
    control_dt = params["control_dt_s"]
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        tracker = Tracker(plan, hello, params)
        init = tracker.targets(0.0 - params["lead_s"])
        init = {n: init[n] for n in hello["joint_names"]}
        send(stream, start_request(
            hello, method=args.method,
            controller={"name": "kpik-grip/main.py", "source_sha256": source_sha256(), "params": params},
            initial_robot={e["episode_id"]: init for e in hello["episodes"]}, control_dt_s=control_dt,
            bodies=tracker.feedback_bodies()))
        states = {e["episode_id"]: {} for e in hello["episodes"]}
        frames = receive(stream)
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                tg = tracker.targets(f["time_s"] + control_dt, f, states[f["episode_id"]])
                cmds[f["episode_id"]] = {"tick": f["tick"], "joint_targets": {n: tg[n] for n in hello["joint_names"]}}
            send(stream, {"type": "step", "commands": cmds})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} at tick {f['tick']}", flush=True)


if __name__ == "__main__":
    main()
