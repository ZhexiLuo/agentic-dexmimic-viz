"""h2r-bench controller client: plays a precomputed joint-target plan (wrist poses + finger joints).

The plan (plan.npz) holds, on the 30 Hz reference clock, a world wrist pose [x,y,z,qw,qx,qy,qz] per hand and the
finger joint targets. Targets are interpolated at the control rate (linear for positions, slerp for wrist
orientation) with a small time lead that compensates the servo lag. Optional closed-loop object correction:
the wrist targets are shifted by a bounded amount proportional to the observed object position error.
"""

import json
import socket
import struct
from pathlib import Path

import numpy as np

PROTOCOL = "h2r-evaluation-v2"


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


def slerp(q0, q1, a):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(dot)
    q = (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)
    return q / np.linalg.norm(q)


class Plan:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.time = z["time_s"]
        self.names = [str(n) for n in z["joint_names"]]
        self.pose_names = [str(n) for n in z["pose_names"]]
        self.scalar = z["scalar"]          # (T, n_scalar) in self.names order
        self.poses = z["poses"]            # (T, n_pose, 7)
        self.lead_s = float(z["lead_s"]) if "lead_s" in z.files else 0.0
        self.init_poses = z["init_poses"] if "init_poses" in z.files else None
        self.fb_params = json.loads(str(z["feedback"])) if "feedback" in z.files else None
        self.ref_time = z["ref_time_s"] if "ref_time_s" in z.files else None
        self.squeeze_dir = z["squeeze_dir"] if "squeeze_dir" in z.files else None
        self.squeeze_weight = z["squeeze_weight"] if "squeeze_weight" in z.files else None
        self.ref_keypoints = ({"left": z["ref_left_keypoints_m"], "right": z["ref_right_keypoints_m"]}
                              if "ref_left_keypoints_m" in z.files else None)

    def make_feedback(self, scene_xml, semantics, joint_names):
        if not self.fb_params or self.ref_keypoints is None:
            return None
        from .feedback import HandFeedback
        extra = {}
        if self.squeeze_dir is not None:
            extra = dict(squeeze_dir=self.squeeze_dir, squeeze_weight=self.squeeze_weight)
        return HandFeedback(scene_xml, semantics, joint_names, self.ref_time, self.ref_keypoints, **self.fb_params,
                            **extra)

    def at(self, t):
        t = float(np.clip(t, self.time[0], self.time[-1]))
        i = int(np.clip(np.searchsorted(self.time, t, side="right") - 1, 0, len(self.time) - 2))
        a = (t - self.time[i]) / (self.time[i + 1] - self.time[i])
        a = float(np.clip(a, 0.0, 1.0))
        out = {}
        sc = (1 - a) * self.scalar[i] + a * self.scalar[i + 1]
        for n, v in zip(self.names, sc):
            out[n] = float(v)
        for k, n in enumerate(self.pose_names):
            p = (1 - a) * self.poses[i, k, :3] + a * self.poses[i + 1, k, :3]
            q = slerp(self.poses[i, k, 3:], self.poses[i + 1, k, 3:], a)
            out[n] = [float(x) for x in p] + [float(x) for x in q]
        return out


def apply_correction(tgt, plan, corr):
    if corr is None:
        return tgt
    out = dict(tgt)
    for k, n in enumerate(plan.pose_names):
        pose = list(out[n])
        side = 0 if n.startswith("left") else 1
        pose[:3] = [float(pose[i] + corr[side][i]) for i in range(3)]
        out[n] = pose
    return out


def run(socket_path, plan_path, method, control_hz=60.0, lead_s=None, task_path=None):
    plan = Plan(plan_path)
    semantics = None
    if task_path is not None:
        import h2r_io
        semantics = h2r_io.load_task(task_path).robot.semantics
    lead = plan.lead_s if lead_s is None else lead_s
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(socket_path)
        hello = receive(stream)
        if hello.get("protocol") != PROTOCOL:
            raise RuntimeError(f"Unsupported protocol: {hello.get('protocol')}")
        dt = hello["dt_s"]
        n_sub = max(1, int(round(1.0 / control_hz / dt)))
        control_dt = n_sub * dt
        names = hello["joint_names"]
        init = plan.at(0.0)
        if plan.init_poses is not None:
            for k, n in enumerate(plan.pose_names):
                init[n] = [float(x) for x in plan.init_poses[k]]
        missing = [n for n in names if n not in init]
        if missing:
            raise RuntimeError(f"Plan misses joints: {missing}")
        init = {n: init[n] for n in names}
        fb = plan.make_feedback(Path(task_path) / "scene.xml", semantics, names) if semantics is not None else None
        if plan.fb_params and fb is None:
            raise RuntimeError("This plan uses closed-loop feedback: pass the task directory (--task)")
        sha = __import__("hashlib").sha256(Path(plan_path).read_bytes()).hexdigest()
        send(stream, {
            "type": "start", "task_id": hello["task_id"],
            "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": method,
                        "controller": {"name": "keypoint-ik-squeeze-feedback", "plan": Path(plan_path).name,
                                       "plan_sha256": sha}},
            "requirements": {"bodies": [], "contacts": False, "control_dt_s": control_dt},
            "initial_robot": {e["episode_id"]: init for e in hello["episodes"]},
        })
        frames = receive(stream)
        while not frames["done"]:
            cmds = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                # targets for the next control period, led by `lead` seconds
                tgt = plan.at(f["time_s"] + control_dt + lead)
                if fb is not None:
                    corr = fb.update(f["episode_id"], f["time_s"], np.asarray(f["robot_q"], float), control_dt)
                    tgt = apply_correction(tgt, plan, corr)
                cmds[f["episode_id"]] = {"tick": f["tick"], "joint_targets": {n: tgt[n] for n in names}}
            send(stream, {"type": "step", "commands": cmds})
            frames = receive(stream)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} (seed {f['seed']}): {f.get('reason')} at tick {f['tick']}")
