"""h2r-bench controller client: contact-aware IK retargeting replayed with servo feedforward.

    python main.py --task <task dir> --socket /tmp/h2r_x.sock --method <name> [--plan plan.npz]

The plan (wrist pose + finger angles per 30 Hz reference frame) is produced by retarget.py from the task's
human reference; it is computed on the fly when --plan is missing and cached at --plan.
"""

import argparse
import hashlib
import json
import socket
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import h2r_io  # noqa: E402
from reference import Reference, smooth_plan  # noqa: E402

PROTOCOL = "h2r-evaluation-v2"
PHYSICS_STEPS_PER_CONTROL = 3   # 300 Hz physics -> 100 Hz control


def send(stream, message):
    payload = json.dumps(message, allow_nan=False).encode()
    stream.sendall(struct.pack(">I", len(payload)) + payload)


def receive(stream):
    def read(count):
        data = b""
        while len(data) < count:
            chunk = stream.recv(count - len(data))
            if not chunk:
                raise ConnectionError("Evaluation server closed the connection")
            data += chunk
        return data

    message = json.loads(read(struct.unpack(">I", read(4))[0]))
    if message.get("type") == "error":
        raise RuntimeError(f"Server rejected the request: {message['message']}")
    return message


def load_or_build_plan(task, path, params):
    if path is not None and Path(path).is_file():
        data = np.load(path)
        return {k: data[k] for k in data.files}
    from retarget import retarget
    plan = retarget(task, **params)
    if path is not None:
        np.savez(path, **plan)
    return plan


class Controller:
    def __init__(self, task, plan, hello, cfg):
        self.cfg = cfg
        sem = task.robot.semantics
        self.side = task.hand_sides[0]
        self.joint_names = hello["joint_names"]
        self.controls = dict(zip(hello["joint_names"], hello["joint_controls"]))
        wrist, fingers = smooth_plan(plan["wrist"], plan["fingers"], cfg["smooth_sigma"])
        self.ref = Reference(plan["time_s"], wrist, fingers)
        self.finger_names = [str(n) for n in plan["finger_names"]]
        self.wrist_joint = sem["hands"][self.side]["arm"]["joints"][0]
        servo = sem["pose_servos"][self.wrist_joint]
        self.kp_t, self.kd_t = servo["kp_translation"], servo["kd_translation"]
        self.kp_r, self.kd_r = servo["kp_rotation"], servo["kd_rotation"]
        import mujoco
        m = mujoco.MjModel.from_xml_path(str(task.path / "scene.xml"))
        body = m.body(servo["body"]).id
        sub = [b for b in range(m.nbody) if self._below(m, b, body)]
        self.mass = float(m.body_mass[sub].sum())
        self.inertia = float(m.body_inertia[body].mean())
        # finger position-servo time constants kv/kp (biasprm = [0, -kp, -kv])
        self.finger_tau = {}
        for a in range(m.nu):
            j = m.joint(int(m.actuator_trnid[a, 0])).name
            kp, kv = m.actuator_gainprm[a, 0], -m.actuator_biasprm[a, 2]
            self.finger_tau[j] = kv / kp if kp > 0 else 0.0
        self.tau = np.array([self.finger_tau.get(n, 0.0) for n in self.finger_names])
        lo = [hello["ctrl_range"][self.joint_names.index(n)][0] for n in self.finger_names]
        hi = [hello["ctrl_range"][self.joint_names.index(n)][1] for n in self.finger_names]
        self.flo, self.fhi = np.array(lo), np.array(hi)
        # unused hands: parked far from the object, open fingers
        self.park = {}
        other = [s for s in sem["hands"] if s != self.side]
        table = hello.get("environment", {}).get("table", {}).get("pos_m", [0, 0, 0.74])
        for s in other:
            arm = sem["hands"][s]["arm"]["joints"][0]
            y = 0.45 if s == "right" else -0.75
            self.park[arm] = [float(table[0]), y, float(table[2]) + 0.55, 1.0, 0.0, 0.0, 0.0]
            for n in sem["hands"][s]["fingers"]["joints"]:
                r = hello["ctrl_range"][self.joint_names.index(n)]
                self.park[n] = float(min(max(0.0, r[0]), r[1]))

    @staticmethod
    def _below(m, b, root):
        while b:
            if b == root:
                return True
            b = int(m.body_parentid[b])
        return False

    def targets(self, t, lead=None):
        cfg = self.cfg
        lead = cfg["lead_s"] if lead is None else lead
        pos, rot, vel, acc, om, al, f, fv = self.ref.sample(t + lead)
        ff = cfg["feedforward"]
        pos_cmd = pos + ff * (self.kd_t * vel + self.mass * acc) / self.kp_t
        rotvec = ff * (self.kd_r * om + self.inertia * al) / self.kp_r
        q = (Rotation.from_rotvec(rotvec) * rot).as_quat(scalar_first=True)
        fcmd = f + cfg["finger_ff"] * self.tau * fv + cfg["finger_squeeze"]
        fcmd = np.clip(fcmd, self.flo, self.fhi)
        out = dict(self.park)
        out[self.wrist_joint] = [float(x) for x in pos_cmd] + [float(x) for x in q]
        for n, v in zip(self.finger_names, fcmd):
            out[n] = float(v)
        return out

    def initial(self):
        pos, rot, *_rest, f, _fv = self.ref.sample(0.0)
        out = dict(self.park)
        out[self.wrist_joint] = [float(x) for x in pos] + [float(x) for x in rot.as_quat(scalar_first=True)]
        for n, v in zip(self.finger_names, np.clip(f, self.flo, self.fhi)):
            out[n] = float(v)
        return out


# Final configuration: open-loop plan replay plus bounded closed-loop plate-orientation feedback on the wrist.
DEFAULT_CFG = {"smooth_sigma": 1.0, "lead_s": 0.0, "feedforward": 1.0, "finger_ff": 1.0, "finger_squeeze": 0.1,
               "feedback": True, "fb_ki": 4.0, "fb_kp": 0.7, "fb_max_deg": 25.0, "fb_drop_m": 0.06}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", required=True)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--method", default="ik-feedforward")
    parser.add_argument("--plan", default=str(HERE / "plan.npz"))
    parser.add_argument("--cfg", default=None, help="JSON overrides of DEFAULT_CFG")
    args = parser.parse_args()

    task = h2r_io.load_task(args.task)
    cfg = dict(DEFAULT_CFG)
    if args.cfg:
        cfg.update(json.loads(args.cfg))
    plan = load_or_build_plan(task, args.plan, cfg.get("ik", {}))
    digest = hashlib.sha256(Path(args.plan).read_bytes()).hexdigest() if Path(args.plan).is_file() else None

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        if hello.get("protocol") != PROTOCOL:
            raise RuntimeError(f"Unsupported protocol: {hello.get('protocol')}")
        ctrl = Controller(task, plan, hello, cfg)
        control_dt = PHYSICS_STEPS_PER_CONTROL * hello["dt_s"]
        init = ctrl.initial()
        feedback = cfg.get("feedback", False)
        bodies = []
        episode_ctrl = {}
        if feedback:
            from feedback import FeedbackController
            obj = next(iter(task.demo.objects.values()))
            bodies = [obj.root_body]
            ref_pos, ref_quat = task.demo.part_pose(obj.root_part)
            for e in hello["episodes"]:
                episode_ctrl[e["episode_id"]] = FeedbackController(task, plan, hello, cfg, ref_pos, ref_quat)
        send(stream, {
            "type": "start", "task_id": hello["task_id"],
            "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": args.method,
                        "controller": {"name": "main.py", "plan_sha256": digest, "cfg": json.dumps(cfg)}},
            "requirements": {"bodies": bodies, "contacts": False, "control_dt_s": control_dt},
            "initial_robot": {e["episode_id"]: init for e in hello["episodes"]},
        })
        frames = receive(stream)
        while not frames["done"]:
            commands = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                t = f["tick"] * hello["dt_s"]
                if feedback:
                    pose = f["bodies"][bodies[0]][:7]
                    targets = episode_ctrl[f["episode_id"]].targets(t, obj_pose=pose)
                else:
                    targets = ctrl.targets(t)
                commands[f["episode_id"]] = {"tick": f["tick"], "joint_targets": targets}
            send(stream, {"type": "step", "commands": commands})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} (seed {f['seed']}): {f.get('reason')} at tick {f['tick']}")


if __name__ == "__main__":
    main()
