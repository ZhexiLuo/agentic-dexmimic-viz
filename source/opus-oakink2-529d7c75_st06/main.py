"""h2r-bench controller client: grasp-aware IK retargeting with servo-inverse wrist control.

    python main.py --socket /tmp/h2r_x.sock --task /path/to/task [--method NAME]

Reads the supplied task (demo + robot) with h2r_io, plans once, then serves every episode in lockstep.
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
from h2r_io.client import send, receive, start_request  # noqa: E402

from policy import TaskPlan, EpisodeController, OBSERVED  # noqa: E402

METHOD = "grasp-aware-ik-servo-inverse"
SOURCES = ["retarget.py", "controller.py", "policy.py", "main.py"]


def source_hash():
    h = hashlib.sha256()
    for name in SOURCES:
        h.update((HERE / name).read_bytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--socket", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--method", default=METHOD)
    ap.add_argument("--params", default=None, help="JSON overrides of policy.DEFAULTS (development)")
    args = ap.parse_args()

    task = h2r_io.load_task(args.task)
    side = task.hand_sides[0]
    params = json.loads(args.params) if args.params else None
    tp = TaskPlan(task, side, params)
    layout = h2r_io.joint_layout(task.robot.semantics)

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names, dt = hello["joint_names"], hello["dt_s"]
        bodies = [task.object_binding["parts"][p] for p in OBSERVED]
        avail = set(hello["observation"]["bodies"])
        if not set(bodies) <= avail:
            raise RuntimeError(f"Bodies unavailable: {set(bodies) - avail}")
        init = tp.initial_targets(names)
        period = tp.p["period_ticks"] * dt
        controller = {"name": METHOD, "sources_sha256": source_hash(), "params": tp.p}
        send(stream, start_request(hello, method=args.method, controller=json.loads(json.dumps(controller)),
                                   initial_robot={e["episode_id"]: init for e in hello["episodes"]},
                                   control_dt_s=period, bodies=bodies))
        episodes = {e["episode_id"]: EpisodeController(tp, dt) for e in hello["episodes"]}
        wq = layout[f"{side}_wrist_joint"][0]
        fingers_idx = [layout[n][0].start for n in tp.finger_joints]
        frames = receive(stream)
        while not frames["done"]:
            commands = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                q = np.asarray(f["robot_q"], float)
                parts = {p: np.asarray(f["bodies"][b][:7], float) for p, b in zip(OBSERVED, bodies)}
                wrist, fingers = episodes[f["episode_id"]].step(f["time_s"], q[wq], parts)
                targets = dict(init)
                targets[f"{side}_wrist_joint"] = [float(x) for x in wrist]
                for n, v in zip(tp.finger_joints, fingers):
                    targets[n] = float(v)
                commands[f["episode_id"]] = {"tick": f["tick"], "joint_targets": targets}
            send(stream, {"type": "step", "commands": commands})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} (seed {f['seed']}): {f.get('reason')} at tick {f['tick']}", flush=True)


if __name__ == "__main__":
    main()
