"""DexRetargetBench controller: IK keypoint retargeting + feedforward/feedback wrist pose servo tracking.

    python main.py --task <task_dir> --socket /tmp/h2r.sock --method <name>
"""

import argparse
import hashlib
import json
import socket
import struct
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

import h2r_io
from plan import build_plan, PARAMS
from wrist_servo import servo_target

PROTOCOL = "h2r-evaluation-v2"
HERE = Path(__file__).resolve().parent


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


def source_sha256():
    h = hashlib.sha256()
    for name in sorted(p.name for p in HERE.glob("*.py")):
        h.update(name.encode()); h.update((HERE / name).read_bytes())
    return h.hexdigest()


class Controller:
    def __init__(self, task, hello, params):
        self.p = params
        self.plan = build_plan(task, params)
        self.names = hello["joint_names"]
        self.layout = h2r_io.joint_layout(task.robot.semantics)
        self.servos = task.robot.semantics["pose_servos"]

    def targets(self, t, robot_q=None, bodies=None):
        out = {}
        off = np.zeros(3)
        if bodies and "object_target" in bodies and self.p["k_obj"] > 0:
            off = np.asarray(bodies["object_target"][:3]) - self.plan["object_pos"](min(t, self.plan["T"]))
            n = np.linalg.norm(off)
            if n > self.p["obj_shift_max_m"]:
                off = off * self.p["obj_shift_max_m"] / n
        for side, hp in self.plan["hands"].items():
            wj = f"{side}_wrist_joint"
            obs = None
            if robot_q is not None and (self.p["kc_t"] > 0 or self.p["kc_r"] > 0):
                qs = np.asarray(robot_q)[self.layout[wj][0]]
                obs = (qs[:3], R.from_quat(qs[3:], scalar_first=True))
            out[wj] = servo_target(hp["traj"], t, self.servos[wj], hp["mass"], hp["inertia"], obs,
                                   self.p["kc_t"], self.p["kc_r"], self.p["lead_s"],
                                   shift=float(hp["grip"](t)) * (self.p["k_obj"] * off + np.array(self.p["grip_offset"]) + np.array([0, 0, self.p["grip_dz"]])),
                                   ff_acc=self.p["ff_acc"]).tolist()
            fing = hp["fingers"](min(max(t + self.p["finger_lead_s"], 0.0), self.plan["T"]))
            for n, v in zip(hp["names"], fing):
                out[n] = float(v)
        for side, rest in self.plan.get("idle", {}).items():
            out.update(rest)
        return {n: out[n] for n in self.names}

    def initial(self):
        out = {}
        for side, hp in self.plan["hands"].items():
            out[f"{side}_wrist_joint"] = hp["wrist0"].tolist()
            for n, v in zip(hp["names"], hp["fingers"](0.0)):
                out[n] = float(v)
        return {n: out[n] for n in self.names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--method", default="ik-ff-servo")
    ap.add_argument("--params", default=None, help="optional JSON overriding plan.PARAMS")
    args = ap.parse_args()
    params = dict(PARAMS)
    if args.params:
        params.update(json.loads(Path(args.params).read_text()) if Path(args.params).is_file() else json.loads(args.params))
    task = h2r_io.load_task(args.task)
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        assert hello["protocol"] == PROTOCOL
        ctl = Controller(task, hello, params)
        dt = hello["dt_s"]
        cdt = round(params["control_dt_s"] / dt) * dt
        init = ctl.initial()
        send(stream, {"type": "start", "task_id": hello["task_id"],
                      "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": args.method,
                                  "controller": {"name": "ik-ff-servo", "source_sha256": source_sha256(),
                                                 "params": params}},
                      "requirements": {"bodies": ["object_target"], "contacts": False, "control_dt_s": cdt},
                      "initial_robot": {e["episode_id"]: init for e in hello["episodes"]}})
        frames = receive(stream)
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                cmds[f["episode_id"]] = {"tick": f["tick"], "joint_targets": ctl.targets(f["time_s"], f["robot_q"], f.get("bodies"))}
            send(stream, {"type": "step", "commands": cmds})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} tick {f['tick']}")


if __name__ == "__main__":
    main()
