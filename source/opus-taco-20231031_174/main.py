"""Plan-replay controller with SE(3) servo compensation for the h2r benchmark.

The plan (plan/plan.npz) is built offline by build_plan.py: it holds the retargeted world wrist pose and the finger
joint angles of both Sharpa Wave hands on a 100 Hz grid. At run time this client
  * feeds the wrist pose forward with a velocity/angular-velocity lead that cancels the pose servo's first-order
    lag, plus a proportional correction from the observed wrist pose,
  * feeds the finger angles forward with a small proportional correction from the observed finger angles,
and returns every joint target of the robot at a 100 Hz control period.
"""
import argparse
import json
import socket
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

PROTOCOL = "h2r-evaluation-v2"
CONTROL_HZ = 100.0
# Pose-servo gains of vw_free_sharpa_wave (task robot semantics): kd/kp gives the lead that cancels the lag.
SERVO = {"kp_t": 300.0, "kd_t": 62.43, "kp_r": 20.0, "kd_r": 4.07}
LEAD_T = SERVO["kd_t"] / SERVO["kp_t"]     # 0.208 s
LEAD_R = SERVO["kd_r"] / SERVO["kp_r"]     # 0.204 s
FEEDBACK_POSITION = 0.7                    # proportional gain on the observed wrist pose error
FEEDBACK_ROTATION = 0.7
FEEDBACK_FINGER = 0.35
LEAD_SCALE = 0.75                          # leave part of the lead to the feedback loop (delay robustness)
# The retargeted reference lies on the table; the initial state is admitted only below 20 mm penetration, so the
# first tenths of a second start a little higher and settle onto the plan.
START_LIFT_M = 0.040
START_LIFT_S = 0.30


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


class Plan:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.arrays = {key: data[key] for key in data.files}
        self.times = self.arrays["control_times"]
        self.metadata = json.loads(str(self.arrays["metadata"]))

    def at(self, tick_time):
        """Index of the plan row for an episode time (nearest grid point, clamped)."""
        return int(np.clip(np.searchsorted(self.times, tick_time - 1e-9, side="right") - 1, 0, len(self.times) - 1))

    def side(self, side):
        return (self.arrays[f"{side}_wrist"], self.arrays[f"{side}_twist"], self.arrays[f"{side}_fingers"],
                [str(n) for n in self.arrays[f"{side}_joint_names"]])


def start_lift(tick_time):
    """Vertical clearance at the very start, decaying to zero over START_LIFT_S."""
    return START_LIFT_M * max(0.0, 1.0 - tick_time / START_LIFT_S) if START_LIFT_S > 0 else 0.0


def commanded_pose(plan_wrist, plan_twist, observed, act_lead=LEAD_SCALE):
    """Wrist target = reference + lead for the servo lag + proportional correction of the observed error."""
    position, quaternion = plan_wrist[:3], plan_wrist[3:]
    desired = Rotation.from_quat(quaternion, scalar_first=True)
    twist = plan_twist
    command_position = position + act_lead * LEAD_T * twist[:3]
    lead_rotation = Rotation.from_rotvec(act_lead * LEAD_R * twist[3:])
    if observed is None:
        return np.r_[command_position, (lead_rotation * desired).as_quat(scalar_first=True)]
    observed_position = np.asarray(observed[:3])
    observed_rotation = Rotation.from_quat(np.asarray(observed[3:7]), scalar_first=True)
    error_position = position - observed_position
    error_rotation = (desired * observed_rotation.inv()).as_rotvec()
    correction = Rotation.from_rotvec(FEEDBACK_ROTATION * error_rotation)
    return np.r_[command_position + FEEDBACK_POSITION * error_position,
                 (correction * lead_rotation * desired).as_quat(scalar_first=True)]


def finger_command(plan_fingers, observed):
    if observed is None:
        return plan_fingers
    return plan_fingers + FEEDBACK_FINGER * (plan_fingers - np.asarray(observed))


def resolve_sides(hello, plan):
    """Hands the task scores; a packaged robot may carry another, which is held still."""
    sides = [side for side in hello["hand_sides"] if side in plan.metadata["hands"]]
    return sides


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    parser.add_argument("--method", default="plan-replay-se3")
    parser.add_argument("--plan", default=str(Path(__file__).with_name("plan") / "plan.npz"))
    args = parser.parse_args()

    plan = Plan(args.plan)
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        if hello.get("protocol") != PROTOCOL:
            raise RuntimeError(f"Unsupported protocol: {hello.get('protocol')}")
        names = hello["joint_names"]
        controls = dict(zip(names, hello["joint_controls"]))
        sides = resolve_sides(hello, plan)
        data = {side: plan.side(side) for side in sides}
        # A pose joint occupies seven columns of the observation vector, a scalar joint one.
        column, cursor = {}, 0
        for name, control in zip(names, hello["joint_controls"]):
            column[name] = cursor
            cursor += 7 if control == "pose" else 1
        pose_joint = {side: f"{side}_wrist_joint" for side in sides}
        finger_columns = {side: np.array([column[n] for n in data[side][3]]) for side in sides}
        rest = {}
        for name, control, bounds, limited in zip(names, hello["joint_controls"], hello["ctrl_range"],
                                                  hello["ctrl_limited"]):
            if control == "pose":
                continue
            rest[name] = min(max(0.0, bounds[0]), bounds[1]) if limited else 0.0

        # Initial pose: the first plan row, which is also the first target.
        initial = {}
        for side in sides:
            wrist, _twist, fingers, joint_names = data[side]
            pose = wrist[0].copy()
            pose[2] += start_lift(0.0)
            initial[pose_joint[side]] = pose.tolist()
            for name, value in zip(joint_names, fingers[0]):
                initial[name] = float(value)
        unresolved = [name for name in names if name not in initial]
        for name in unresolved:
            initial[name] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0] if controls[name] == "pose" else rest[name]
        episodes = [e["episode_id"] for e in hello["episodes"]]
        send(stream, {
            "type": "start", "task_id": hello["task_id"],
            "binding": {"demo_id": hello["demo_id"], "robot_id": hello["robot_id"], "method": args.method,
                        "controller": {"name": "plan-replay-se3", "plan": str(args.plan),
                                       "plan_sha256": _sha256(args.plan),
                                       "hands": sides, "control_hz": CONTROL_HZ}},
            "requirements": {"bodies": [], "contacts": False, "control_dt_s": 1.0 / CONTROL_HZ},
            "initial_robot": {identity: initial for identity in episodes}})

        frames = receive(stream)
        while not frames["done"]:
            commands = {}
            for frame in frames["episodes"]:
                if frame["done"]:
                    continue
                tick_time = frame["tick"] * hello["dt_s"]
                row = plan.at(tick_time)
                observed = np.asarray(frame["robot_q"], dtype=float)
                targets = {}
                for side in sides:
                    wrist, twist, fingers, joint_names = data[side]
                    command = commanded_pose(wrist[row], twist[row], observed[column[pose_joint[side]]:
                                                                             column[pose_joint[side]] + 7])
                    command[2] += start_lift(tick_time)
                    targets[pose_joint[side]] = command.tolist()
                    ang = finger_command(fingers[row], observed[finger_columns[side]])
                    for name, value in zip(joint_names, ang):
                        targets[name] = float(np.clip(value, -3.0, 3.0))
                for name in unresolved:
                    targets[name] = initial[name]
                commands[frame["episode_id"]] = {"tick": frame["tick"], "joint_targets": targets}
            send(stream, {"type": "step", "commands": commands})
            frames = receive(stream)
        for frame in frames["episodes"]:
            print(f"episode {frame['episode_id']} (seed {frame['seed']}): {frame.get('reason')} "
                  f"at tick {frame['tick']}")


def _sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
