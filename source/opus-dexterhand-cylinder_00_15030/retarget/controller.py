"""Hand-tracking controller for the h2r-bench evaluation protocol.

The controller plays a precomputed pose plan (wrist pose + 22 finger angles on the 30 Hz
reference grid, interpolated to the control period) and adds proportional feedback on the
measured wrist pose and finger angles so that servo lag and the sim-dr action/observation
delays do not accumulate.

Protocol: 4-byte big-endian length + UTF-8 JSON per message, one connection for all episodes.
"""

import argparse
import json
import os
import socket
import struct

import numpy as np

from .kinematics import quat_to_matrix, slerp

PROTOCOL = "h2r-evaluation-v2"
CONTROL_HZ = 100.0            # control period; a whole number of 300 Hz physics steps
DEFAULT_PLAN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "plan_left.npz")


# --------------------------------------------------------------------------- protocol transport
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


# --------------------------------------------------------------------------- plan
class Plan:
    """Reference plan sampled at ``fps`` on a uniform grid, interpolated at arbitrary times."""

    def __init__(self, path=DEFAULT_PLAN, fps=30.0):
        with np.load(path, allow_pickle=False) as data:
            self.time_s = np.asarray(data["time_s"], dtype=float)
            self.wrist_pos = np.asarray(data["wrist_pos"], dtype=float)
            self.wrist_quat = np.asarray(data["wrist_quat"], dtype=float)
            self.finger_q = np.asarray(data["finger_q"], dtype=float)
            self.finger_joint_names = [str(name) for name in data["finger_joint_names"]]
        self.fps = float(fps)
        self.n = len(self.time_s)
        self.start_s = float(self.time_s[0])
        self.duration_s = float(self.time_s[-1] - self.time_s[0])

    def _locate(self, t):
        span = self.time_s[-1] - self.time_s[0]
        s = (np.clip(t, self.time_s[0], self.time_s[-1]) - self.time_s[0]) / span * (self.n - 1)
        i0 = int(np.floor(s))
        i1 = min(i0 + 1, self.n - 1)
        return i0, i1, float(s - i0)

    def sample(self, t):
        """Wrist position, wxyz quaternion and finger angles at time ``t``."""
        i0, i1, alpha = self._locate(t)
        position = (1.0 - alpha) * self.wrist_pos[i0] + alpha * self.wrist_pos[i1]
        quat = slerp(self.wrist_quat[i0], self.wrist_quat[i1], np.array(alpha))
        fingers = (1.0 - alpha) * self.finger_q[i0] + alpha * self.finger_q[i1]
        return position, quat, fingers

    def at_index(self, index):
        index = int(np.clip(index, 0, self.n - 1))
        return self.wrist_pos[index], self.wrist_quat[index], self.finger_q[index]


# --------------------------------------------------------------------------- joint layout
class JointLayout:
    """Widths of every joint in the flat ``robot_q``/``joint_targets`` layout."""

    def __init__(self, hello):
        self.names = list(hello["joint_names"])
        self.units = list(hello["joint_units"])
        self.controls = list(hello["joint_controls"])
        self.width = [7 if unit == "pose_wxyz" else 1 for unit in self.units]
        self.offset = np.cumsum([0] + self.width[:-1]).tolist()
        self.total = int(sum(self.width))

    def split(self, flat):
        flat = np.asarray(flat, dtype=float).reshape(-1)
        if flat.size != self.total:
            raise ValueError(f"state has {flat.size} entries, expected {self.total}")
        return {name: flat[self.offset[i]:self.offset[i] + self.width[i]] for i, name in enumerate(self.names)}


def pose_error(reference_pos, reference_quat, actual_pos, actual_quat):
    """Position error and rotation vector (world frame) taking the actual pose to the reference."""
    position = np.asarray(reference_pos, dtype=float) - np.asarray(actual_pos, dtype=float)
    rot_reference = quat_to_matrix(np.asarray(reference_quat, dtype=float))
    rot_actual = quat_to_matrix(np.asarray(actual_quat, dtype=float))
    delta = rot_reference @ rot_actual.T
    angle = np.arccos(np.clip((np.trace(delta) - 1.0) / 2.0, -1.0, 1.0))
    if angle < 1e-9:
        return position, np.zeros(3)
    axis = np.array([delta[2, 1] - delta[1, 2], delta[0, 2] - delta[2, 0], delta[1, 0] - delta[0, 1]])
    norm = np.linalg.norm(axis)
    if norm < 1e-9:
        return position, np.zeros(3)
    return position, axis / norm * angle


def apply_rotation(quat, rotvec):
    from .kinematics import axis_angle, matrix_to_quat

    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-12:
        return np.asarray(quat, dtype=float)
    rot = axis_angle(rotvec / angle, np.array(angle))
    return matrix_to_quat(rot @ quat_to_matrix(np.asarray(quat, dtype=float)))


# --------------------------------------------------------------------------- controller
class Controller:
    """Plan playback with proportional feedback on the measured wrist pose and finger angles."""

    def __init__(self, plan, hello, method, mirror_side="right", feedback=True):
        self.plan = plan
        self.hello = hello
        self.method = method
        self.layout = JointLayout(hello)
        self.dt_s = float(hello["dt_s"])
        self.control_dt_s = 1.0 / CONTROL_HZ
        steps = self.control_dt_s / self.dt_s
        if abs(steps - round(steps)) > 1e-9:
            raise SystemExit("control period is not a whole number of physics steps")
        self.pose_joints = [n for n, c in zip(self.layout.names, self.layout.controls) if c == "pose"]
        self.position_joints = [n for n, c in zip(self.layout.names, self.layout.controls) if c == "position"]
        self.velocity_joints = [n for n, c in zip(self.layout.names, self.layout.controls) if c == "velocity"]
        side = plan.finger_joint_names[0].split("_")[0]
        self.side = side
        self.plan_wrist = f"{side}_wrist_joint"
        if self.plan_wrist not in self.pose_joints:
            raise SystemExit(f"plan target joint {self.plan_wrist} not in {self.pose_joints}")
        for name in plan.finger_joint_names:
            if name not in self.layout.names:
                raise SystemExit(f"plan joint {name} missing from the robot")
        self.feedback = feedback
        self.position = dict(k=0.75, limit=0.06)      # translation correction gain, metres
        self.rotation = dict(k=0.75, limit=0.35)      # rotation correction gain, radians
        self.finger_k = 0.6
        self.lead_s = 0.0
        # Unused hand: park it away from the object with fingers relaxed.
        if mirror_side in ("right", "left"):
            self.idle_pose_joint = f"{mirror_side}_wrist_joint"
            self.idle_wrist = [0.0, 0.34, 1.20, 1.0, 0.0, 0.0, 0.0]
        else:
            self.idle_pose_joint = None
            self.idle_wrist = None

    # -- targets -----------------------------------------------------------------
    def initial_targets(self):
        position, quat, fingers = self.plan.at_index(0)
        target = {}
        for name in self.layout.names:
            if name == self.plan_wrist:
                target[name] = np.concatenate([position, quat]).tolist()
            elif name in self.plan.finger_joint_names:
                target[name] = float(fingers[self.plan.finger_joint_names.index(name)])
            elif name == self.idle_pose_joint:
                target[name] = list(self.idle_wrist)
            elif name in self.velocity_joints:
                target[name] = 0.0
            else:
                target[name] = 0.0
        return target

    def targets(self, frame):
        """Joint targets for one active episode frame."""
        t = float(frame["tick"]) * self.dt_s + self.lead_s
        position, quat, fingers = self.plan.sample(t)
        target = {}
        state = self.layout.split(frame["robot_q"]) if (self.feedback and frame.get("robot_q") is not None) else None
        if state is not None:
            actual = state.get(self.plan_wrist)
            if actual is not None and actual.size == 7:
                error_p, error_r = pose_error(position, quat, actual[:3], actual[3:7])
                norm = np.linalg.norm(error_p)
                gain = min(1.0, self.position["limit"] / max(norm, 1e-9))
                position = position + self.position["k"] * gain * error_p
                angle = np.linalg.norm(error_r)
                gain = min(1.0, self.rotation["limit"] / max(angle, 1e-9))
                quat = apply_rotation(quat, self.rotation["k"] * gain * error_r)
        for index, name in enumerate(self.layout.names):
            if name == self.plan_wrist:
                target[name] = np.concatenate([position, quat]).tolist()
            elif name in self.plan.finger_joint_names:
                desired = float(fingers[self.plan.finger_joint_names.index(name)])
                if state is not None:
                    actual = float(state[name][0])
                    desired = desired + self.finger_k * (desired - actual)
                target[name] = float(np.clip(desired, *self._ctrl_range(frame, name)))
            elif name == self.idle_pose_joint:
                target[name] = list(self.idle_wrist)
            elif name in self.velocity_joints:
                target[name] = 0.0
            else:
                target[name] = 0.0
        return target

    def _ctrl_range(self, frame, name):
        ranges = self.hello.get("ctrl_range")
        limited = self.hello.get("ctrl_limited")
        index = self.layout.names.index(name)
        if not ranges or not limited or not limited[index]:
            return (-10.0, 10.0)
        return (float(ranges[index][0]), float(ranges[index][1]))


def run(socket_path, method, plan_path, feedback=True, max_seconds=None):
    plan = Plan(plan_path)
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(socket_path)
        hello = receive(stream)
        if hello.get("protocol") != PROTOCOL:
            raise SystemExit(f"unsupported protocol {hello.get('protocol')}")
        controller = Controller(plan, hello, method, feedback=feedback)
        initial = controller.initial_targets()
        bodies = []
        object_parts = (hello.get("object") or {}).get("parts") or {}
        for value in object_parts.values():
            if isinstance(value, str) and value not in bodies:
                bodies.append(value)
        send(stream, {
            "type": "start",
            "task_id": hello["task_id"],
            "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": method,
                        "controller": {"name": "retarget/plan-left", "plan": os.path.basename(plan_path),
                                       "sha256": plan_sha256(plan_path)}},
            "requirements": {"bodies": bodies, "contacts": False, "control_dt_s": controller.control_dt_s},
            "initial_robot": {episode["episode_id"]: initial for episode in hello["episodes"]},
        })
        frames = receive(stream)
        while not frames["done"]:
            commands = {}
            for frame in frames["episodes"]:
                if frame.get("done"):
                    continue
                commands[frame["episode_id"]] = {"tick": frame["tick"],
                                                 "joint_targets": controller.targets(frame)}
            send(stream, {"type": "step", "commands": commands})
            frames = receive(stream)
        for frame in frames["episodes"]:
            print(f"episode {frame['episode_id']} (seed {frame['seed']}): "
                  f"{frame.get('reason')} at tick {frame['tick']}")


def plan_sha256(path):
    import hashlib

    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--socket", required=True)
    parser.add_argument("--method", default="hand-plan-ik")
    parser.add_argument("--plan", default=DEFAULT_PLAN)
    parser.add_argument("--no-feedback", action="store_true", help="Disable closed-loop correction")
    args = parser.parse_args(argv)
    run(args.socket, args.method, args.plan, feedback=not args.no_feedback)


if __name__ == "__main__":
    main()
