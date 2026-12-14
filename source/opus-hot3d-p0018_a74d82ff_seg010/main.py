"""DexRetargetBench controller: IK-retargeted, grasp-tightened, feedforward-compensated replay of the human demo.

    python main.py --socket /tmp/h2r.sock --task /path/to/task [--method NAME]

Builds the plan offline (plan.py / retarget.py) from the task's demo, then serves all evaluation episodes over the
bench socket, sending interpolated joint / wrist-pose targets every control period.
"""

import argparse
import hashlib
import json
import socket
import sys
from pathlib import Path

import numpy as np
import mujoco

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import h2r_io  # noqa: E402
from h2r_io.client import send, receive, start_request  # noqa: E402
from plan import Plan  # noqa: E402
from controller import Controller  # noqa: E402

METHOD = "ik-grasp-ff-replay"
CONTROL_DT = 1.0 / 100.0
LEAD_S = 0.008  # half the mean action lag + a little: targets are looked up slightly ahead


def source_sha256():
    h = hashlib.sha256()
    for name in ("main.py", "plan.py", "retarget.py", "controller.py", "params.json"):
        p = HERE / name
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()


def load_params():
    p = HERE / "params.json"
    return json.loads(p.read_text()) if p.exists() else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--method", default=METHOD)
    args = ap.parse_args()

    task = h2r_io.load_task(args.task)
    model = mujoco.MjModel.from_xml_path(str(Path(args.task) / "scene.xml"))
    params = load_params()
    plan = Plan(model, task.demo, task.hand_sides, task.robot.semantics, params.get("plan"))
    ctl = Controller(plan, params.get("ctrl"))
    lead = params.get("lead_s", LEAD_S)
    control_dt = params.get("control_dt_s", CONTROL_DT)

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        # robot_q layout: a pose joint takes 7 columns
        offsets, k = {}, 0
        for n, u in zip(names, hello["joint_units"]):
            offsets[n] = k
            k += 7 if u == "pose_wxyz" else 1
        obj_body = "object_" + task.demo.part_order[0]
        bodies = [obj_body] if obj_body in hello["observation"]["bodies"] else []
        init = plan.initial()
        missing = [n for n in names if n not in init]
        if missing:
            raise RuntimeError(f"plan misses joints {missing}")
        controller = {"name": "ik-grasp-ff-replay", "source_sha256": source_sha256(), "params": params}
        send(stream, start_request(hello, method=args.method, controller=controller,
                                   initial_robot={e["episode_id"]: init for e in hello["episodes"]},
                                   control_dt_s=control_dt, bodies=bodies))
        frames = receive(stream)
        while not frames["done"]:
            commands = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                q = f["robot_q"]
                wrist = {s: (q[offsets[f"{s}_wrist_joint"]:offsets[f"{s}_wrist_joint"] + 3],
                             q[offsets[f"{s}_wrist_joint"] + 3:offsets[f"{s}_wrist_joint"] + 7]) for s in plan.sides}
                ob = f.get("bodies", {}).get(obj_body) if bodies else None
                obj = (ob[:3], ob[3:7]) if ob else None
                tgt = ctl.command(f["episode_id"], f["time_s"], f["time_s"] + control_dt + lead, control_dt, wrist, obj)
                commands[f["episode_id"]] = {"tick": f["tick"], "joint_targets": {n: tgt[n] for n in names}}
            send(stream, {"type": "step", "commands": commands})
            frames = receive(stream)
            if frames.get("type") == "error":
                raise RuntimeError(frames["message"])
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} tick {f['tick']}")


if __name__ == "__main__":
    main()
