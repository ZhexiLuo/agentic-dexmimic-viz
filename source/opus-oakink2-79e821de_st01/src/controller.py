"""Closed-loop h2r-bench controller.

The wrist of this robot is a floating carriage under a spring-damper pose servo: for a commanded path it
settles a distance behind it, of order (kd / kp) times the path speed, plus an inertia term. `Model` holds
that inverse so the carriage follows the retargeted reference instead of trailing it. A proportional
correction on the measured wrist and the carried object removes what is left.
"""
import json
import socket
import struct

import numpy as np

from traj import Plan, quat_exp_scale, quat_from_rotvec, quat_mul, quat_rotvec

PROTOCOL = "h2r-evaluation-v2"


def send(stream, message):
    payload = json.dumps(message, allow_nan=False, separators=(",", ":")).encode()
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


class Model:
    """Inverse of the wrist pose servo and the plan playback parameters."""

    def __init__(self, plan, alpha_t=0.207, beta_t=0.0067, alpha_r=0.20, feedback=0.35,
                 hold_gain=0.55, max_hold_correction=0.05, hold_smoothing=0.5, ramp_s=0.25, joint_lead=0.0,
                 grip_close=(), grip_close_rad=0.0, grip_start=0.0, grip_stop=0.0, grip_ramp=0.25,
                 grip_hold_limit=0.05, wrist_twist_deg=0.0, twist_side="right", twist_start=0.0,
                 twist_stop=0.0, twist_ramp=0.25, twist_axis=(0.0, 0.0, 1.0), press_m=0.0,
                 press_object="", press_start=0.0, press_stop=0.0, press_ramp=0.25):
        self.plan = plan
        self.alpha_t, self.beta_t, self.alpha_r = alpha_t, beta_t, alpha_r
        self.feedback = feedback
        self.hold_gain, self.max_hold = hold_gain, max_hold_correction
        self.hold_smoothing = hold_smoothing
        self.ramp_s = max(ramp_s, 1e-6)
        self.joint_lead = joint_lead
        self.grip_close = tuple(grip_close)
        self.grip_close_rad = float(grip_close_rad)
        self.grip_start, self.grip_stop, self.grip_ramp = float(grip_start), float(grip_stop), max(float(grip_ramp), 1e-6)
        self.grip_hold_limit = float(grip_hold_limit)
        self.wrist_twist = np.deg2rad(float(wrist_twist_deg)) * np.asarray(twist_axis, dtype=float)
        self.twist_side = twist_side
        self.twist_start, self.twist_stop = float(twist_start), float(twist_stop)
        self.twist_ramp = max(float(twist_ramp), 1e-6)
        self.press_m = float(press_m)
        self.press_object = press_object
        self.press_start, self.press_stop = float(press_start), float(press_stop)
        self.press_ramp = max(float(press_ramp), 1e-6)
        self.hold_state = {}
        self.layout = None
        self.t0 = float(plan.time[0])

    def reference(self, side, t):
        """Commanded wrist pose and finger joints for reference time `t`, with the servo lag inverted."""
        state = self.plan.sample_state(side, t)
        ramp = min(max((t - self.t0) / self.ramp_s, 0.0), 1.0)
        position = state["position"] + ramp * (self.alpha_t * state["velocity"] + self.beta_t * state["acceleration"])
        orientation = quat_mul(state["orientation"],
                              quat_exp_scale(state["body_rate"], ramp * self.alpha_r))
        if self.press_m and self.press_object:
            # Press the hand toward the carried object's reference centre inside a window: a deeper jam of the
            # digits into the object, which is what turns a light touch into a grasp on this roll.
            ramp_in = min(max((t - self.press_start) / self.press_ramp, 0.0), 1.0)
            ramp_out = min(max((self.press_stop - t) / self.press_ramp, 0.0), 1.0)
            amount = min(ramp_in, ramp_out)
            if amount > 0:
                toward = self.plan.object_ref(self.press_object, t) - position
                norm = float(np.linalg.norm(toward))
                if norm > 1e-9:
                    position = position + (self.press_m * amount / norm) * toward
        if np.any(self.wrist_twist) and side == self.twist_side:
            # A fixed twist about a world axis inside a window: lets the grip counter the torque the object
            # picks up while it is dragged out.
            ramp_in = min(max((t - self.twist_start) / self.twist_ramp, 0.0), 1.0)
            ramp_out = min(max((self.twist_stop - t) / self.twist_ramp, 0.0), 1.0)
            amount = min(ramp_in, ramp_out)
            orientation = quat_mul(quat_from_rotvec(self.wrist_twist * amount), orientation)
        joints = state["joints"] + self.joint_lead * state["joint_velocity"]
        if self.grip_close and self.grip_close_rad:
            # A graspable closing: rotate the listed joints toward the palm inside the grasp window, ramped in
            # and out, so the pads press on the carried object instead of just touching it.
            ramp_in = min(max((t - self.grip_start) / self.grip_ramp, 0.0), 1.0)
            ramp_out = min(max((self.grip_stop - t) / self.grip_ramp, 0.0), 1.0)
            amount = self.grip_close_rad * min(ramp_in, ramp_out)
            names = self.plan.hands[side]["joint_names"]
            for joint in self.grip_close:
                if joint in names:
                    joints[names.index(joint)] += amount
        return position, orientation, joints, state

    def targets(self, frame, t, holds):
        """Named-free targets per side: (position, orientation, joints) with drift corrections applied."""
        out = {}
        states = {}
        for side in self.plan.hands:
            position, orientation, joints, state = self.reference(side, t)
            out[side] = [position, orientation, joints]
            states[side] = state
        observed = frame.get("bodies") or {}
        measured = self.measured_wrist(frame)
        for side, name, start, stop in holds:
            key = (side, name)
            if name not in observed or not (start <= t <= stop):
                self.hold_state[key] = np.zeros(3)
                continue
            drift = self.plan.object_ref(name, t) - np.asarray(observed[name][:3], dtype=float)
            if np.linalg.norm(drift) > self.grip_hold_limit:
                # The object is not following the hand (missed or lost grasp): chasing it would only drag the
                # hand off the reference, so the correction stays off.
                self.hold_state[key] = np.zeros(3)
                continue
            error = np.clip(drift, -self.max_hold, self.max_hold)
            previous = self.hold_state.get(key, np.zeros(3))
            correction = previous + self.hold_smoothing * (self.hold_gain * error - previous)
            self.hold_state[key] = correction
            out[side][0] = out[side][0] + correction
        if self.feedback and measured is not None:
            for side, (position, orientation) in measured.items():
                reference = states[side]["position"]
                out[side][0] = out[side][0] + self.feedback * (reference - position)
                out[side][1] = quat_mul(out[side][1], quat_from_rotvec(
                    self.feedback * quat_rotvec(quat_mul(np.r_[out[side][1][0], -out[side][1][1:]], orientation))))
        return out

    def measured_wrist(self, frame):
        q = frame.get("robot_q")
        if not q or self.layout is None:
            return None
        return {side: (np.asarray(q[column:column + 3], dtype=float),
                       np.asarray(q[column + 3:column + 7], dtype=float))
                for side, column in self.layout.items()}

    def command(self, hello, frame, t, holds):
        targets = self.targets(frame, t, holds)
        command = {}
        for name, control in zip(hello["joint_names"], hello["joint_controls"]):
            side = "left" if name.startswith("left") else "right"
            position, orientation, joints = targets[side]
            if control == "pose":
                command[name] = [float(v) for v in np.r_[position, orientation]]
            elif control == "velocity":
                command[name] = 0.0
            else:
                command[name] = float(joints[self.plan.hands[side]["joint_names"].index(name)])
        return command


def run(socket_path, method, plan_path, controller_record, holds=(), **options):
    plan = Plan(plan_path)
    model = Model(plan, **options)
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(socket_path)
        hello = receive(stream)
        if hello.get("protocol") != PROTOCOL:
            raise RuntimeError(f"unsupported protocol: {hello.get('protocol')}")
        command_dt = float(hello["dt_s"])
        # Columns of the recorded joint vector for each pose joint, for the measurement feedback.
        layout, offset = {}, 0
        for name, unit in zip(hello["joint_names"], hello["joint_units"]):
            width = 7 if unit == "pose_wxyz" else 1
            if unit == "pose_wxyz":
                layout["left" if name.startswith("left") else "right"] = offset
            offset += width
        model.layout = layout
        initial = {}
        for name, control, bounds, limited in zip(hello["joint_names"], hello["joint_controls"],
                                                  hello["ctrl_range"], hello["ctrl_limited"]):
            side = "left" if name.startswith("left") else "right"
            position, orientation, joints = model.reference(side, float(plan.time[0]))[:3]
            if control == "pose":
                value = [float(v) for v in np.r_[position, orientation]]
            elif control == "velocity":
                value = 0.0
            else:
                value = float(joints[plan.hands[side]["joint_names"].index(name)])
                if limited:
                    value = float(min(max(value, bounds[0]), bounds[1]))
            initial[name] = value
        bodies = sorted({name for _, name, _, _ in holds})
        send(stream, {"type": "start", "task_id": hello["task_id"],
                      "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"],
                                  "method": method, "controller": controller_record},
                      "requirements": {"bodies": bodies, "contacts": False, "control_dt_s": command_dt},
                      "initial_robot": {e["episode_id"]: initial for e in hello["episodes"]}})
        frames = receive(stream)
        reasons = {}
        dt = hello["dt_s"]
        while not frames["done"]:
            commands = {}
            for episode in frames["episodes"]:
                if episode.get("done"):
                    continue
                commands[episode["episode_id"]] = {
                    "tick": episode["tick"],
                    "joint_targets": model.command(hello, episode, episode["tick"] * dt, holds)}
            send(stream, {"type": "step", "commands": commands})
            frames = receive(stream)
        for episode in frames["episodes"]:
            reasons[episode["seed"]] = (episode.get("reason"), episode["tick"])
        return reasons
