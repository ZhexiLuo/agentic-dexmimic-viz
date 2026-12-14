"""h2r-bench controller: replays the precomputed retargeting plan with servo feed-forward and contact squeeze.

Wrist pose targets: reference pose plus kd/kp * velocity + M/kp * acceleration feed-forward so the critically damped
pose servo tracks the planned wrist trajectory without steady lag. Finger targets: IK joint angles plus a flexion
offset on fingers that the human reference has in contact with the object (grip force from position servos).
"""

import json
import socket
import struct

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


def slerp_series(times, quats, t):
    """Piecewise slerp of a unit-quaternion series at time t."""
    i = int(np.clip(np.searchsorted(times, t) - 1, 0, len(times) - 2))
    a = float(np.clip((t - times[i]) / (times[i + 1] - times[i]), 0.0, 1.0))
    q0, q1 = quats[i], quats[i + 1].copy()
    if np.dot(q0, q1) < 0:
        q1 = -q1
    d = float(np.clip(np.dot(q0, q1), -1, 1))
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
    else:
        th = np.arccos(d)
        q = (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)
    return q / np.linalg.norm(q)


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_exp(v):
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.array([1.0, 0, 0, 0])
    return np.concatenate([[np.cos(th / 2)], np.sin(th / 2) * v / th])


def quat_conj(q):
    return np.asarray(q) * [1, -1, -1, -1]


def quat_log(q):
    q = q if q[0] >= 0 else -q
    v = q[1:]
    s = np.linalg.norm(v)
    if s < 1e-12:
        return np.zeros(3)
    return 2 * np.arctan2(s, q[0]) * v / s


def quat_rotate(q, v):
    return quat_mul(quat_mul(q, np.concatenate([[0.0], v])), quat_conj(q))[1:]


class ObjectFeedback:
    """Rigid-grasp correction: move both wrists as if attached to the object, to cancel its pose error."""

    def __init__(self, params):
        self.p = params
        self.integral = np.zeros(3)
        self.last_t = None

    def correction(self, t, ref_pos, ref_quat, obs):
        """Return (centre, translation, rotation quaternion) applied to the planned wrist poses."""
        if obs is None or not self.p.get("fb_kp", 0.0):
            return ref_pos, np.zeros(3), np.array([1.0, 0, 0, 0])
        pos, quat = np.asarray(obs[:3]), np.asarray(obs[3:7])
        e = ref_pos - pos
        # fade out once the object is lost: a grasp correction cannot recover it and would drag the hands away
        fade = float(np.clip(1.0 - (np.linalg.norm(e) - self.p["fb_fade_m"]) / self.p["fb_fade_m"], 0.0, 1.0))
        dt = 0.0 if self.last_t is None else max(0.0, t - self.last_t)
        self.last_t = t
        self.integral = np.clip(self.integral + e * dt, -self.p["fb_imax"], self.p["fb_imax"])
        trans = fade * (self.p["fb_kp"] * e + self.p["fb_ki"] * self.integral)
        n = np.linalg.norm(trans)
        if n > self.p["fb_max_m"]:
            trans *= self.p["fb_max_m"] / n
        rv = fade * quat_log(quat_mul(ref_quat, quat_conj(quat))) * self.p["fb_kr"]
        a = np.linalg.norm(rv)
        if a > self.p["fb_max_rad"]:
            rv *= self.p["fb_max_rad"] / a
        return ref_pos, trans, quat_exp(rv)


class PlanPolicy:
    def __init__(self, plan, servos, params):
        self.p = params
        self.t = plan["time_s"]
        self.sides = [str(s) for s in plan["sides"]]
        self.plan = plan
        self.servos = servos
        dt = np.gradient(self.t)
        self.ff = {}
        for s in self.sides:
            pos = plan[f"{s}_wrist_pos"]
            vel = np.gradient(pos, self.t, axis=0)
            acc = np.gradient(vel, self.t, axis=0)
            q = plan[f"{s}_wrist_quat"].copy()
            for i in range(1, len(q)):
                if np.dot(q[i], q[i - 1]) < 0:
                    q[i] = -q[i]
            # body-frame angular velocity: w = 2 * conj(q) * dq/dt
            dq = np.gradient(q, self.t, axis=0)
            w = np.array([2 * quat_mul(q[i] * [1, -1, -1, -1], dq[i])[1:] for i in range(len(q))])
            alpha = np.gradient(w, self.t, axis=0)
            self.ff[s] = dict(pos=pos, vel=vel, acc=acc, quat=q, w=w, alpha=alpha)

    def wrist_target(self, side, t, corr=None):
        f, sv = self.ff[side], self.servos[f"{side}_wrist_joint"]
        tt = np.clip(t, self.t[0], self.t[-1])
        interp = lambda a: np.array([np.interp(tt, self.t, a[:, k]) for k in range(a.shape[1])])
        pos, vel, acc = interp(f["pos"]), interp(f["vel"]), interp(f["acc"])
        mass = self.p["carriage_mass"]
        target = pos + self.p["ff_vel"] * sv["kd_translation"] / sv["kp_translation"] * vel \
            + self.p["ff_acc"] * mass / sv["kp_translation"] * acc
        squeeze = self.p.get(f"squeeze_m_{side}", self.p.get("squeeze_m", 0.0))
        if squeeze and f"{side}_squeeze_dir" in self.plan:
            gate = np.interp(tt, self.t, self.plan[f"{side}_hand_gate"])
            direction = interp(self.plan[f"{side}_squeeze_dir"])
            direction = direction / max(np.linalg.norm(direction), 1e-9)
            target = target + squeeze * gate * direction
        q = slerp_series(self.t, f["quat"], tt)
        w = interp(f["w"])
        alpha = interp(f["alpha"])
        q = quat_mul(q, quat_exp(self.p["ff_vel"] * sv["kd_rotation"] / sv["kp_rotation"] * w
                                 + self.p.get("ff_racc", 0.0) * self.p.get("rot_inertia", 0.2) / sv["kp_rotation"] * alpha))
        if corr is not None:
            centre, trans, rq = corr
            target = centre + quat_rotate(rq, target - centre) + trans
            q = quat_mul(rq, q)
        return list(target) + list(q / np.linalg.norm(q))

    def apply_residual(self, side, t, w):
        """Optimised open-loop residual wrist offset (optimize_residual.py), if present in the plan."""
        if f"{side}_res_pos" not in self.plan:
            return w
        tt = np.clip(t, self.t[0], self.t[-1])
        dp = np.array([np.interp(tt, self.t, self.plan[f"{side}_res_pos"][:, k]) for k in range(3)])
        dr = np.array([np.interp(tt, self.t, self.plan[f"{side}_res_rot"][:, k]) for k in range(3)])
        return list(np.asarray(w[:3]) + dp) + list(quat_mul(quat_exp(dr), np.asarray(w[3:])))

    def object_reference(self, t):
        tt = np.clip(t, self.t[0], self.t[-1])
        pos = np.array([np.interp(tt, self.t, self.plan["obj_pos"][:, k]) for k in range(3)])
        return pos, slerp_series(self.t, self.plan["obj_quat"], tt)

    def finger_targets(self, side, t):
        tt = np.clip(t, self.t[0], self.t[-1])
        names = [str(n) for n in self.plan[f"{side}_finger_names"]]
        q = self.plan[f"{side}_fingers_cmd"]
        return {n: float(np.interp(tt, self.t, q[:, k])) for k, n in enumerate(names)}


def run(sock_path, plan_path, method, params):
    plan = dict(np.load(plan_path, allow_pickle=False))
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(sock_path)
        hello = receive(stream)
        if hello.get("protocol") != PROTOCOL:
            raise RuntimeError(f"Unsupported protocol: {hello.get('protocol')}")
        servos = params["pose_servos"]
        policy = PlanPolicy(plan, servos, params)
        names, controls = hello["joint_names"], dict(zip(hello["joint_names"], hello["joint_controls"]))
        ranges = dict(zip(names, hello["ctrl_range"]))
        limited = dict(zip(names, hello["ctrl_limited"]))
        lead = params["lead_s"]

        use_fb = bool(params.get("fb_kp", 0.0)) and "obj_pos" in plan
        feedback = {}

        def targets(t, frame=None):
            out = {}
            corr = None
            if frame is not None and use_fb:
                fb = feedback.setdefault(frame["episode_id"], ObjectFeedback(params))
                ref_pos, ref_quat = policy.object_reference(t)
                obs = frame.get("bodies", {}).get("object_bottom")
                corr = fb.correction(t, ref_pos, ref_quat, obs)
            for side in ("left", "right"):
                if side in policy.sides:
                    out[f"{side}_wrist_joint"] = policy.apply_residual(side, t, policy.wrist_target(side, t + lead, corr))
                    out.update(policy.finger_targets(side, t + lead))
            for n in names:
                if n not in out:
                    out[n] = 0.0
                if controls[n] == "position" and limited[n]:
                    out[n] = float(np.clip(out[n], ranges[n][0], ranges[n][1]))
            return out

        init = {n: v for n, v in targets(0.0).items()}
        # start exactly on the plan (no lead / feed-forward at rest)
        for side in policy.sides:
            f = policy.ff[side]
            init[f"{side}_wrist_joint"] = list(f["pos"][0]) + list(f["quat"][0])
        dt = hello["dt_s"]
        control_dt = dt * params["control_ticks"]
        send(stream, {
            "type": "start", "task_id": hello["task_id"],
            "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": method,
                        "controller": {"name": "keypoint-ik-ff-squeeze", "plan_sha256": params["plan_sha256"]}},
            "requirements": {"bodies": ["object_bottom"] if use_fb else [], "contacts": False, "control_dt_s": control_dt},
            "initial_robot": {e["episode_id"]: init for e in hello["episodes"]},
        })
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
            print(f"episode {f['episode_id']} (seed {f['seed']}): {f.get('reason')} at tick {f['tick']}")
