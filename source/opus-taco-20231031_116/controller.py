"""Closed-loop tracking controller for an IK retargeting plan (h2r-evaluation-v2 client).

Wrist: the plan's world pose plus feedforward that cancels the PD pose servo's lag (damping on absolute
velocity and the carriage inertia), plus a slow integral term on the observed wrist pose error, which removes
the sag caused by a held object's weight. Fingers: the plan's joint angles plus an optional grip bias.
"""

import socket

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline

from h2r_io.client import send, receive

PROTOCOL = "h2r-evaluation-v2"


class Reference:
    """Smooth, differentiable interpolation of the per-hand plan on the 30 Hz reference clock."""

    def __init__(self, time_s, plan, sides):
        self.t0, self.t1 = float(time_s[0]), float(time_s[-1])
        self.hands = {}
        for s in sides:
            quat = plan[f"{s}_quat"].copy()
            for i in range(1, len(quat)):
                if np.dot(quat[i], quat[i - 1]) < 0:
                    quat[i] = -quat[i]
            rot = Rotation.from_quat(quat, scalar_first=True)
            self.hands[s] = dict(pos=CubicSpline(time_s, plan[f"{s}_pos"], bc_type="clamped"),
                                 rot=RotationSpline(time_s, rot),
                                 fq=CubicSpline(time_s, plan[f"{s}_fq"], bc_type="clamped"),
                                 names=[str(n) for n in plan[f"{s}_names"]])

    def set_objects(self, demo):
        self.time_s = np.asarray(demo.time_s, float)
        self.objects = {p: demo.part_pose(p) for p in demo.part_order}

    def offset(self, spec, t):
        """World-frame wrist offset: a vector fixed in a reference object's frame, ramped over a time window."""
        pos, quat = self.objects[spec["part"]]
        i = int(np.clip(np.searchsorted(self.time_s, t), 0, len(self.time_s) - 1))
        a, b = spec["window"]
        ramp = spec.get("ramp_s", 0.15)
        w = float(np.clip((t - a) / ramp, 0, 1) * np.clip((b - t) / ramp, 0, 1))
        return w * (Rotation.from_quat(quat[i], scalar_first=True).apply(np.asarray(spec["local"], float)))

    def at(self, side, t):
        t = float(np.clip(t, self.t0, self.t1))
        h = self.hands[side]
        return (h["pos"](t), h["pos"](t, 1), h["pos"](t, 2), h["rot"](t), h["rot"](t, 1), h["rot"](t, 2), h["fq"](t))


class Controller:
    def __init__(self, hello, task, ref, params):
        self.hello, self.ref, self.p = hello, ref, params
        self.names = hello["joint_names"]
        self.controls = dict(zip(self.names, hello["joint_controls"]))
        self.sides = list(task.hand_sides)
        servos = task.robot.semantics["pose_servos"]
        self.servo = {s: servos[f"{s}_wrist_joint"] for s in self.sides}
        # robot_q layout: pose joints take 7 columns
        self.qcol = {}
        c = 0
        for n, u in zip(self.names, hello["joint_units"]):
            self.qcol[n] = c
            c += 7 if u == "pose_wxyz" else 1
        self.integral = {}
        self.ranges = {n: (r, l) for n, r, l in zip(self.names, hello["ctrl_range"], hello["ctrl_limited"])}

    def initial(self):
        pose = {}
        for n, c in self.controls.items():
            pose[n] = 0.0
        for s in self.sides:
            p, _, _, r, _, _, fq = self.ref.at(s, self.ref.t0)
            pose[f"{s}_wrist_joint"] = list(map(float, p)) + list(map(float, r.as_quat(scalar_first=True)))
            for n, v in zip(self.ref.hands[s]["names"], fq):
                pose[n] = float(v)
        # unused hands (none for bimanual tasks) stay at their default pose
        for n in self.names:
            if self.controls[n] == "pose" and n.split("_")[0] not in self.sides:
                side = n.split("_")[0]
                pose[n] = [0.0, -0.6 if side == "left" else 0.6, 1.2, 1.0, 0.0, 0.0, 0.0]
        return pose

    def targets(self, frame, eid):
        p = self.p
        t = frame["time_s"]
        q = np.asarray(frame["robot_q"], float)
        dt = p["control_dt"]
        out = {}
        for s in self.sides:
            sv = self.servo[s]
            tl = t + p["lead_s"]
            pos, vel, acc, rot, w, alpha, _ = self.ref.at(s, tl)
            off = p.get("obj_offset", {}).get(s)
            if off is not None:
                pos = pos + self.ref.offset(off, tl)
            fq = self.ref.at(s, t + p.get("finger_lead_s", 0.0))[6]
            # translation: F = kp (x_cmd - x) - kd v  =>  x_cmd = x + (M a + kd v)/kp
            cmd_p = pos + (p["mass"] * acc + sv["kd_translation"] * vel) / sv["kp_translation"]
            # rotation (world-frame angular velocity from RotationSpline is in the body frame? -> convert)
            # RotationSpline derivatives are rotation-vector rates ~ world angular velocity for small steps.
            tau = (p["inertia"] * alpha + sv["kd_rotation"] * w) / sv["kp_rotation"]
            # integral correction on observed pose error (observation is lagged; use reference at t - obs_lag)
            c = self.qcol[f"{s}_wrist_joint"]
            obs_p, obs_q = q[c:c + 3], q[c + 3:c + 7]
            rp, _, _, rr, _, _, _ = self.ref.at(s, t - p["obs_lag_s"])
            if off is not None:
                rp = rp + self.ref.offset(off, t - p["obs_lag_s"])
            key = (eid, s)
            I = self.integral.setdefault(key, [np.zeros(3), np.zeros(3)])
            if t > p["int_start_s"]:
                ep = rp - obs_p
                er = (Rotation.from_quat(obs_q, scalar_first=True).inv() * rr).as_rotvec()  # body frame
                I[0] = np.clip(I[0] + p["ki_p"] * ep * dt, -p["int_max_p"], p["int_max_p"])
                I[1] = np.clip(I[1] + p["ki_r"] * er * dt, -p["int_max_r"], p["int_max_r"])
            cmd_p = cmd_p + I[0]
            # tau is in the body frame for the servo (body angular velocity); rot spline rates are in world frame
            # for the left-multiplied convention; apply as a world-frame rotation correction.
            cmd_r = rot * Rotation.from_rotvec(tau + I[1])
            out[f"{s}_wrist_joint"] = list(map(float, cmd_p)) + list(map(float, cmd_r.as_quat(scalar_first=True)))
            grip = p.get("grip", {}).get(s)
            for i, (n, v) in enumerate(zip(self.ref.hands[s]["names"], fq)):
                if grip is not None:
                    v = v + grip(t, n)
                (lo, hi), lim = self.ranges[n]
                out[n] = float(np.clip(v, lo, hi)) if lim else float(v)
        for n in self.names:
            if n not in out:
                out[n] = self.init_pose[n]
        return out


def run(socket_path, task, plan, params, method):
    ref = Reference(np.asarray(task.demo.time_s, float), plan, task.hand_sides)
    ref.set_objects(task.demo)
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(socket_path)
        hello = receive(stream)
        assert hello.get("protocol") == PROTOCOL, hello.get("protocol")
        ctl = Controller(hello, task, ref, params)
        steps = max(1, round(params["control_dt"] / hello["dt_s"]))
        params["control_dt"] = steps * hello["dt_s"]
        pose = ctl.initial()
        ctl.init_pose = pose
        send(stream, {
            "type": "start", "task_id": hello["task_id"],
            "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": method,
                        "controller": params.get("controller", {"name": method})},
            "requirements": {"bodies": [], "contacts": False, "control_dt_s": params["control_dt"]},
            "initial_robot": {e["episode_id"]: pose for e in hello["episodes"]},
        })
        frames = receive(stream)
        while not frames["done"]:
            send(stream, {"type": "step", "commands": {
                f["episode_id"]: {"tick": f["tick"], "joint_targets": ctl.targets(f, f["episode_id"])}
                for f in frames["episodes"] if not f["done"]}})
            frames = receive(stream)
        return [(f["episode_id"], f.get("seed"), f.get("reason"), f["tick"]) for f in frames["episodes"]]
