"""Plan playback: joint targets for the benchmark socket protocol, from the stored control-rate plan.

The plan holds, per control tick, the world wrist pose and the 22 finger angles of each hand.  The wrist is
driven by a spring-damper pose servo whose bandwidth is well below the speed of the human motion, so the
commanded pose is the plan pose advanced by ``lead_s`` plus a state-feedback term.  Fingers are position
servos; a small proportional term on the measured joint angle keeps the grasp closed against contact.
"""

import json
import socket
import struct

import numpy as np

PROTOCOL = "h2r-evaluation-v2"


def quat_conj(q):
    return np.r_[q[0], -np.asarray(q[1:])]


def quat_mul(a, b):
    return np.r_[a[0] * b[0] - a[1:] @ b[1:], a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:])]


def quat_rotvec(q):
    q = np.asarray(q, float)
    n = np.linalg.norm(q)
    if n <= 0:
        return np.zeros(3)
    q = q / n
    if q[0] < 0:
        q = -q
    s = np.linalg.norm(q[1:])
    return 2 * np.arctan2(s, q[0]) * q[1:] / s if s > 1e-12 else np.zeros(3)


def rotvec_quat(v):
    a = np.linalg.norm(v)
    if a < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return np.r_[np.cos(a / 2), np.sin(a / 2) * np.asarray(v) / a]


def nlerp(q0, q1, f):
    q1 = -q1 if np.dot(q0, q1) < 0 else q1
    out = (1 - f) * np.asarray(q0, float) + f * np.asarray(q1, float)
    return out / np.linalg.norm(out)


class PlanPlayer:
    """Reference plan -> joint targets, with servo-model lead and state feedback."""

    def __init__(self, plan, params=None):
        self.plan = plan
        self.hz = float(plan["control_hz"])
        self.n = int(plan["n_ctrl"])
        self.sides = [str(s) for s in plan["hand_sides"]]
        p = dict(lead_s=0.0, alpha_p=0.0, alpha_r=0.0, k_finger=0.0)
        p.update(params or {})
        self.params = p

    def _at(self, side, t):
        u = float(np.clip(t * self.hz, 0, self.n - 1))
        i0 = int(np.floor(u))
        i1 = min(i0 + 1, self.n - 1)
        f = u - i0
        pos = self.plan[f"{side}_wrist_pos"]
        quat = self.plan[f"{side}_wrist_quat"]
        fing = self.plan[f"{side}_fingers"]
        p = pos[i0] + f * (pos[i1] - pos[i0])
        q = quat[i0] if f == 0.0 else nlerp(quat[i0], quat[i1], f)
        return p, q, fing[i0] + f * (fing[i1] - fing[i0])

    def initial_targets(self):
        out = {}
        for side in self.sides:
            out[f"{side}_wrist_joint"] = np.r_[self.plan[f"{side}_wrist_pos"][0],
                                               self.plan[f"{side}_wrist_quat"][0]].tolist()
            for name, value in zip(self.plan[f"{side}_finger_names"], self.plan[f"{side}_fingers"][0]):
                out[str(name)] = float(value)
        return out

    def _ff(self, side, tick):
        i = int(np.clip(tick, 0, self.n - 1))
        return self.plan[f"{side}_wrist_target"][i], self.plan[f"{side}_finger_target"][i]

    def targets(self, tick, robot_q):
        """Joint targets for one episode's state at `tick` (physics tick index)."""
        if "left_wrist_target" in self.plan or "right_wrist_target" in self.plan:
            return self._targets_ff(tick, robot_q)
        return self._targets_plain(tick, robot_q)

    def _targets_ff(self, tick, robot_q):
        """Inverse-dynamics feedforward targets plus a light state feedback on the wrist."""
        p = self.params
        lead = int(round(p["lead_s"] * self.hz))
        out = {}
        for side in self.sides:
            w_t, f_t = self._ff(side, tick + lead)
            ref_p, ref_q, ref_f = self._at(side, tick / self.hz)
            cmd_p, cmd_q = np.array(w_t[:3]), np.array(w_t[3:])
            if p["alpha_p"] or p["alpha_r"]:
                measured = np.asarray(robot_q[f"{side}_wrist_joint"], float)
                cmd_p = cmd_p + p["alpha_p"] * (ref_p - measured[:3])
                err_rot = quat_rotvec(quat_mul(quat_conj(measured[3:7]), ref_q))
                cmd_q = quat_mul(cmd_q, rotvec_quat(p["alpha_r"] * err_rot))
            out[f"{side}_wrist_joint"] = np.r_[cmd_p, cmd_q / np.linalg.norm(cmd_q)].tolist()
            names = self.plan[f"{side}_finger_names"]
            q_cmd = np.array(f_t, float)
            if p["k_finger"]:
                q_cmd = q_cmd + p["k_finger"] * (ref_f - np.array([robot_q[str(n)] for n in names], float))
            q_cmd = np.clip(q_cmd, self.plan[f"{side}_finger_lo"], self.plan[f"{side}_finger_hi"])
            for name, value in zip(names, q_cmd):
                out[str(name)] = float(value)
        return out

    def _targets_plain(self, tick, robot_q):
        t = tick / self.hz
        p = self.params
        out = {}
        for side in self.sides:
            ref_p, ref_q, ref_f = self._at(side, t)
            cmd_p, cmd_q = ref_p.copy(), ref_q.copy()
            if p["lead_s"]:
                cmd_p, cmd_q, _ = self._at(side, t + p["lead_s"])
            measured = np.asarray(robot_q[f"{side}_wrist_joint"], float)
            meas_p, meas_q = measured[:3], measured[3:7]
            cmd_p = cmd_p + p["alpha_p"] * (ref_p - meas_p)
            err_rot = quat_rotvec(quat_mul(quat_conj(meas_q), ref_q))
            cmd_q = quat_mul(cmd_q, rotvec_quat(p["alpha_r"] * err_rot))
            out[f"{side}_wrist_joint"] = np.r_[cmd_p, cmd_q / np.linalg.norm(cmd_q)].tolist()
            names = self.plan[f"{side}_finger_names"]
            q_cmd = ref_f + p["k_finger"] * (ref_f - np.array([robot_q[str(n)] for n in names], float))
            q_cmd = np.clip(q_cmd, self.plan[f"{side}_finger_lo"], self.plan[f"{side}_finger_hi"])
            for name, value in zip(names, q_cmd):
                out[str(name)] = float(value)
        return out


def split_state(hello, robot_q):
    """One frame's joint state as a name -> value dict (7 numbers for a pose joint, one per scalar joint)."""
    out, i = {}, 0
    for name, unit in zip(hello["joint_names"], hello["joint_units"]):
        if unit == "pose_wxyz":
            out[name] = np.asarray(robot_q[i:i + 7], float)
            i += 7
        else:
            out[name] = float(robot_q[i])
            i += 1
    return out


def send(stream, message):
    payload = json.dumps(message, allow_nan=False).encode()
    stream.sendall(struct.pack(">I", len(payload)) + payload)


def receive(stream):
    def read(count):
        data = b""
        while len(data) < count:
            chunk = stream.recv(count - len(data))
            if not chunk:
                raise ConnectionError("evaluation server closed the connection")
            data += chunk
        return data

    message = json.loads(read(struct.unpack(">I", read(4))[0]))
    if message.get("type") == "error":
        raise RuntimeError(f"server rejected the request: {message['message']}")
    return message


def run_client(socket_path, plan, method, params=None, controller_record=None, verbose=False):
    """Connect to evaluate-server, run the plan on every episode until they end."""
    player = PlanPlayer(plan, params)
    control_dt = 1.0 / float(plan["control_hz"])
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(socket_path)
        hello = receive(stream)
        if hello.get("protocol") != PROTOCOL:
            raise RuntimeError(f"unsupported protocol: {hello.get('protocol')}")
        initial = player.initial_targets()
        initial = {k: v for k, v in initial.items()}  # every joint by name
        send(stream, {
            "type": "start", "task_id": hello["task_id"],
            "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": method,
                        "controller": controller_record or {"name": "reference-plan-playback"}},
            "requirements": {"bodies": [], "contacts": False, "control_dt_s": control_dt},
            "initial_robot": {e["episode_id"]: initial for e in hello["episodes"]},
        })
        frames = receive(stream)
        n = 0
        while not frames["done"]:
            commands = {}
            for f in frames["episodes"]:
                if f["done"]:
                    continue
                targets = player.targets(int(f["tick"]), split_state(hello, f["robot_q"]))
                commands[f["episode_id"]] = {"tick": int(f["tick"]), "joint_targets": targets}
            send(stream, {"type": "step", "commands": commands})
            frames = receive(stream)
            n += 1
            if verbose and n % 300 == 0:
                print(f"  tick batch {n}", flush=True)
        for f in frames["episodes"]:
            print(f"episode {f['episode_id']} (seed {f['seed']}): {f.get('reason')} at tick {f['tick']}")
        return n
