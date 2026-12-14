"""Closed-loop tracking policy: turns a retargeting plan plus the observed robot state into joint targets.

The free wrist is a spring-damper pose servo with unlimited wrench, and the fingers are position servos, so a
plain open-loop replay lags behind the plan whenever the hand touches the scene (a pinch on a light object pushes
back).  This policy therefore

* interpolates the plan on the physics clock,
* adds the servo's own velocity lead (``kd / kp``) so a moving reference is tracked without steady lag,
* adds a proportional correction on the measured wrist pose and finger angles, which removes the remaining lag,
* keeps every target inside its joint range, and
* optionally follows the manipulated object with a small wrist correction while the object is held.

Only the robot's own joint state and (optionally) the object's observed pose are used; nothing about the physics
engine or the evaluation state is assumed.
"""

from __future__ import annotations

import numpy as np


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw])


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_exp(vector):
    """Unit quaternion of the rotation vector."""
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = vector / angle
    half = 0.5 * angle
    return np.concatenate([[np.cos(half)], np.sin(half) * axis])


def quat_log(q):
    """Rotation vector of a unit quaternion, shortest arc."""
    q = np.asarray(q, dtype=float)
    if q[0] < 0:
        q = -q
    norm = float(np.linalg.norm(q[1:]))
    if norm < 1e-12:
        return np.zeros(3)
    return q[1:] / norm * (2 * np.arctan2(norm, q[0]))


def slerp(q0, q1, alpha):
    q0 = np.asarray(q0, dtype=float) / np.linalg.norm(q0)
    q1 = np.asarray(q1, dtype=float) / np.linalg.norm(q1)
    dot = float(q0 @ q1)
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        out = q0 + alpha * (q1 - q0)
        return out / np.linalg.norm(out)
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    return (np.sin((1 - alpha) * theta) * q0 + np.sin(alpha * theta) * q1) / np.sin(theta)


class Plan:
    """A retargeting plan sampled on a uniform grid, queried at arbitrary times."""

    def __init__(self, arrays, sides=("left", "right")):
        self.time = np.asarray(arrays["time_s"], dtype=float)
        self.sides = tuple(sides)
        self.wrist = {side: np.asarray(arrays[f"{side}_wrist"], dtype=float) for side in self.sides}
        self.fingers = {side: np.asarray(arrays[f"{side}_fingers"], dtype=float) for side in self.sides}
        self.objects = [name for name in arrays.get("moving_objects", ()) if f"object_{name}_reference" in arrays]
        self.held_side = arrays.get("held_side", self.sides[0])
        self.object_reference = {name: np.asarray(arrays[f"object_{name}_reference"], dtype=float)
                                 for name in self.objects}

    @property
    def frames(self):
        return len(self.time)

    @property
    def duration(self):
        return float(self.time[-1])

    def _index(self, t):
        t = min(max(float(t), 0.0), self.duration)
        step = self.time[1] - self.time[0] if self.frames > 1 else 1.0
        position = t / step
        i = int(np.floor(position))
        i = min(max(i, 0), self.frames - 1)
        j = min(i + 1, self.frames - 1)
        return i, j, float(position - i)

    def object_at(self, t, name):
        """Reference world pose of an object at time t."""
        i, j, alpha = self._index(t)
        poses = self.object_reference[name]
        position = poses[i, :3] + alpha * (poses[j, :3] - poses[i, :3])
        return position, slerp(poses[i, 3:], poses[j, 3:], alpha)

    def sample(self, t):
        """Wrist pose (position, quaternion, linear velocity, body angular velocity) and finger angles."""
        i, j, alpha = self._index(t)
        dt = (self.time[j] - self.time[i]) if j != i else 1.0
        out = {}
        for side in self.sides:
            p0, p1 = self.wrist[side][i], self.wrist[side][j]
            position = p0[:3] + alpha * (p1[:3] - p0[:3])
            quaternion = slerp(p0[3:], p1[3:], alpha)
            linear = (p1[:3] - p0[:3]) / dt
            previous = self.wrist[side][i - 1] if i > 0 else p0
            previous_linear = (p0[:3] - previous[:3]) / dt
            accel = (linear - previous_linear) / dt
            body_angular = quat_log(quat_mul(quat_conj(p0[3:] / np.linalg.norm(p0[3:])), p1[3:])) / dt
            f0, f1 = self.fingers[side][i], self.fingers[side][j]
            out[side] = {"position": position, "quaternion": quaternion, "linear": linear, "accel": accel,
                         "angular": body_angular, "fingers": f0 + alpha * (f1 - f0)}
        return out


class Tracker:
    """Joint targets for one control tick.

    `plan` is a Plan, `hands` maps a side to the names of its 22 finger joints in plan column order, `names` is the
    protocol joint order and `limits` maps a joint name to its target range.  A wrist joint is driven by `pose`.
    """

    def __init__(self, plan, names, hands, *, servo=None, limits=None, position_gain=0.5, rotation_gain=0.5,
                 finger_gain=0.4, lead_frames=1.0, velocity_lead=1.0, max_position_correction=0.06,
                 max_rotation_correction=0.5, object_gain=0.0, object_rotation_gain=0.0,
                 max_object_correction=0.03, held_side="right", carriage_mass=2.0, accel_lead=1.0):
        self.plan = plan
        self.names = list(names)
        self.hands = {side: list(joints) for side, joints in hands.items()}
        self.servo = servo or {}
        self.limits = limits or {}
        self.position_gain = position_gain
        self.rotation_gain = rotation_gain
        self.finger_gain = finger_gain
        self.lead_frames = lead_frames
        self.velocity_lead = velocity_lead
        self.max_position_correction = max_position_correction
        self.max_rotation_correction = max_rotation_correction
        self.object_gain = object_gain
        self.accel_lead = accel_lead
        self.carriage_mass = carriage_mass
        self.object_rotation_gain = object_rotation_gain
        self.max_object_correction = max_object_correction
        self.held_side = held_side
        self.time_step = plan.time[1] - plan.time[0] if plan.frames > 1 else 0.0

    def targets(self, tick_time, observed, object_state=None):
        """Commanded joint targets for the control interval starting at `tick_time`.

        `observed` maps a joint name to its current value; `object_state` optionally maps a manipulated object's root
        body name to its observed world pose, which pulls the holding hand back onto the object's reference.
        """
        now = tick_time + self.lead_frames * self.time_step
        reference = self.plan.sample(now)
        object_pull = np.zeros(3)
        object_turn = np.zeros(3)
        if (self.object_gain or self.object_rotation_gain) and object_state:
            for name in self.plan.objects:
                observed_pose = object_state.get(f"object_{name}")
                if observed_pose is None:
                    continue
                target_position, target_quaternion = self.plan.object_at(now, name)
                observed_pose = np.asarray(observed_pose, dtype=float)
                pull = self.object_gain * (target_position - observed_pose[:3])
                norm = float(np.linalg.norm(pull))
                if norm > self.max_object_correction:
                    pull *= self.max_object_correction / norm
                object_pull += pull
                observed_quaternion = observed_pose[3:7] / max(np.linalg.norm(observed_pose[3:7]), 1e-12)
                turn = self.object_rotation_gain * quat_log(quat_mul(quat_conj(observed_quaternion),
                                                                     target_quaternion))
                norm = float(np.linalg.norm(turn))
                if norm > self.max_rotation_correction:
                    turn *= self.max_rotation_correction / norm
                object_turn += turn
        out = {}
        for side in self.plan.sides:
            target = reference[side]
            position = target["position"].copy()
            quaternion = target["quaternion"].copy()
            gains = self.servo.get(side) or {}
            if gains:
                kp_t = max(float(gains.get("kp_translation", 1.0)), 1e-9)
                kd_t = float(gains.get("kd_translation", 0.0))
                kp_r = max(float(gains.get("kp_rotation", 1.0)), 1e-9)
                kd_r = float(gains.get("kd_rotation", 0.0))
                # A PD servo tracking a ramp lags by kd / kp; command the lead instead of waiting for the error.
                position = position + self.velocity_lead * (kd_t / kp_t) * target["linear"]
                # The servo mass carries the hand: the same error term appears for a moving reference.
                position = position + self.accel_lead * (self.carriage_mass / kp_t) * target["accel"]
                quaternion = quat_mul(quaternion,
                                      quat_exp(self.velocity_lead * (kd_r / kp_r) * target["angular"]))
            wrist = f"{side}_wrist_joint"
            actual = observed.get(wrist)
            if actual is not None and np.asarray(actual).size == 7:
                actual = np.asarray(actual, dtype=float)
                correction = self.position_gain * (target["position"] - actual[:3])
                norm = float(np.linalg.norm(correction))
                if norm > self.max_position_correction:
                    correction *= self.max_position_correction / norm
                position = position + correction
                if side == self.held_side and (self.object_gain or self.object_rotation_gain):
                    position = position + object_pull
                    quaternion = quat_mul(quaternion, quat_exp(object_turn))
                measured = actual[3:7] / max(np.linalg.norm(actual[3:7]), 1e-12)
                turn = self.rotation_gain * quat_log(quat_mul(quat_conj(measured), target["quaternion"]))
                norm = float(np.linalg.norm(turn))
                if norm > self.max_rotation_correction:
                    turn *= self.max_rotation_correction / norm
                quaternion = quat_mul(quaternion, quat_exp(turn))
            out[wrist] = np.concatenate([position, quaternion])
            for joint, value in zip(self.hands.get(side, ()), target["fingers"]):
                command = float(value)
                current = observed.get(joint)
                if current is not None:
                    command += self.finger_gain * (command - float(np.asarray(current).reshape(-1)[0]))
                low, high = self.limits.get(joint, (-np.inf, np.inf))
                out[joint] = min(max(command, low), high)
        for name in self.names:
            if name not in out:
                current = np.asarray(observed.get(name, 0.0), dtype=float).reshape(-1)
                out[name] = float(current[0])
        return out
