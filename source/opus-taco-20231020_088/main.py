"""h2r-bench controller: keypoint-IK retargeting with pinch-closure grasp and servo feedforward.

    python main.py --task <task dir> --socket /tmp/h2r_x.sock [--config config.json] [--method NAME]
"""
import argparse
import hashlib
import json
import os
import socket
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))

import numpy as np  # noqa: E402
import h2r_io  # noqa: E402
from pipeline import build_ik, build_plan, load_config  # noqa: E402
from feedback import ObjectFeedback  # noqa: E402
from grasp import window  # noqa: E402

PROTOCOL = "h2r-evaluation-v2"
METHOD = "kpik-pinch-ff"


def send(stream, message):
    payload = json.dumps(message, allow_nan=False).encode()
    stream.sendall(struct.pack(">I", len(payload)) + payload)


def receive(stream):
    def read(n):
        data = b""
        while len(data) < n:
            chunk = stream.recv(n - len(data))
            if not chunk:
                raise ConnectionError("server closed")
            data += chunk
        return data
    msg = json.loads(read(struct.unpack(">I", read(4))[0]))
    if msg.get("type") == "error":
        raise RuntimeError(msg["message"])
    return msg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--config", default=os.path.join(HERE, "config.json"))
    ap.add_argument("--method", default=METHOD)
    ap.add_argument("--plan-cache", default=None, help="optional npz to save/load the IK result")
    args = ap.parse_args()

    task = h2r_io.load_task(args.task)
    cfg = load_config(args.config)
    if args.plan_cache and os.path.exists(args.plan_cache):
        ik = dict(np.load(args.plan_cache))
    else:
        ik = build_ik(task, cfg, log=lambda s: print(s, flush=True))
        if args.plan_cache:
            np.savez(args.plan_cache, **ik)
    plan = build_plan(task, cfg, ik)
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    control_steps = int(cfg.get("control_steps", 3))
    lead = float(cfg.get("lead_s", 0.0))
    fbc = cfg.get("feedback")
    fb = ObjectFeedback(task.demo, fbc["objects"], fbc) if fbc else None
    gates = {s: window(len(task.demo.time_s), *fbc["win"][s]) for s in fbc["objects"]} if fbc else {}
    bodies = sorted({f"object_{o}" for o in fbc["objects"].values()}) if fbc else []

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        assert hello["protocol"] == PROTOCOL, hello.get("protocol")
        names = hello["joint_names"]
        dt = hello["dt_s"]
        sem = task.robot.semantics

        def targets(t, frame=None):
            out = {}
            for side in ("left", "right"):
                fj = sem["hands"][side]["fingers"]["joints"]
                if side in plan.sides:
                    pose, fing = plan.targets(side, t, lead)
                    if fb is not None and frame is not None and side in gates:
                        obs = (frame.get("bodies") or {}).get(f"object_{fbc['objects'][side]}")
                        g = float(np.interp(t * 30.0, np.arange(len(gates[side])), gates[side]))
                        pose = fb.correct(frame["episode_id"], side, t, pose, obs, g)
                else:  # unused hand: park far away (not the case for bimanual tasks)
                    pose, fing = [0.0, 0.6 if side == "right" else -0.6, 1.2, 1, 0, 0, 0], np.zeros(len(fj))
                out[f"{side}_wrist_joint"] = [float(v) for v in pose]
                for j, v in zip(fj, fing):
                    out[j] = float(v)
            return {n: out[n] for n in names}

        init = targets(0.0)
        # initial finger targets clipped to ranges
        for n, rng, lim in zip(names, hello["ctrl_range"], hello["ctrl_limited"]):
            if lim and not isinstance(init[n], list):
                init[n] = min(max(init[n], rng[0]), rng[1])
        send(stream, {"type": "start", "task_id": hello["task_id"],
                      "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": args.method,
                                  "controller": {"name": METHOD, "config_sha256": cfg_hash}},
                      "requirements": {"bodies": bodies, "contacts": False, "control_dt_s": control_steps * dt},
                      "initial_robot": {e["episode_id"]: init for e in hello["episodes"]}})
        frames = receive(stream)
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                cmds[f["episode_id"]] = {"tick": f["tick"], "joint_targets": targets(f["tick"] * dt, f)}
            send(stream, {"type": "step", "commands": cmds})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} tick {f['tick']}", flush=True)


if __name__ == "__main__":
    main()
