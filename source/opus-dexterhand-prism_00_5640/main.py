"""DexRetargetBench controller client for the Prism_00_5640 (dexterhand) task on vw_free_sharpa_wave.

Connects to `h2r-bench evaluate-server` over a Unix socket, builds the plan from the task (keypoint IK of the
human hand + object-aware rolling controller, see controller.py), and streams joint targets for every episode.

    python main.py --socket /tmp/h2r_x.sock --task /path/to/task --method <method>
"""
import argparse
import hashlib
import os
import socket
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import h2r_io  # noqa: E402
from h2r_io import client  # noqa: E402

from controller import CONTROL_DT, ReplayPlan, ReplayController  # noqa: E402

METHOD = "opus-ik-rolling"


def source_sha256():
    h = hashlib.sha256()
    files = [n for n in sorted(os.listdir(HERE)) if n.endswith(".py")] + ["assets/plan.npz"]
    for name in files:
        with open(os.path.join(HERE, name), "rb") as f:
            h.update(name.encode() + f.read())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--socket", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--method", default=METHOD)
    args = ap.parse_args()

    task = h2r_io.load_task(args.task)
    plan = ReplayPlan(task, os.path.join(HERE, "assets", "plan.npz"))
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = client.receive(stream)
        if hello.get("protocol") != client.PROTOCOL:
            raise RuntimeError(f"Unsupported protocol {hello.get('protocol')}")
        plan.bind(hello)
        ctrls = {e["episode_id"]: ReplayController(plan, e) for e in hello["episodes"]}
        init = {eid: c.initial_robot() for eid, c in ctrls.items()}
        client.send(stream, client.start_request(
            hello, method=args.method,
            controller={"name": "main.py", "source_sha256": source_sha256()},
            initial_robot=init, control_dt_s=CONTROL_DT, bodies=plan.bodies, contacts=False))
        frames = client.receive(stream)
        if frames.get("type") == "error":
            raise RuntimeError(frames["message"])
        while not frames["done"]:
            cmds = {f["episode_id"]: {"tick": f["tick"], "joint_targets": ctrls[f["episode_id"]].step(f)}
                    for f in frames["episodes"] if not f["done"]}
            client.send(stream, {"type": "step", "commands": cmds})
            frames = client.receive(stream)
            if frames.get("type") == "error":
                raise RuntimeError(frames["message"])
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} tick {f['tick']}")


if __name__ == "__main__":
    main()
