"""Plan playback: Catmull-Rom positions/joints and slerped wrist orientation, with derivatives.

The wrist of this robot is a floating carriage driven by a spring-damper pose servo, so a target path is
tracked with a lag of order `kd / kp` in position and in rotation. `sample_state` returns the reference and
its first two derivatives so the controller can command the inverse of that lag.
"""
import numpy as np


def _segment(times, t):
    x = min(max(t, times[0]), times[-1])
    i = int(np.searchsorted(times, x, side="right") - 1)
    i = min(max(i, 0), len(times) - 2)
    t0, t1 = times[i], times[i + 1]
    u = 0.0 if t1 <= t0 else (x - t0) / (t1 - t0)
    return i, u, t1 - t0


def _hermite(p0, p1, p2, p3, u, dt):
    """Catmull-Rom value, first and second derivative w.r.t. time."""
    u2, u3 = u * u, u * u * u
    m1 = (p2 - p0) / 2.0
    m2 = (p3 - p1) / 2.0
    value = (2 * u3 - 3 * u2 + 1) * p1 + (u3 - 2 * u2 + u) * m1 + (-2 * u3 + 3 * u2) * p2 + (u3 - u2) * m2
    dvalue = ((6 * u2 - 6 * u) * p1 + (3 * u2 - 4 * u + 1) * m1 + (-6 * u2 + 6 * u) * p2 + (3 * u2 - 2 * u) * m2) / dt
    d2value = ((12 * u - 6) * p1 + (6 * u - 4) * m1 + (-12 * u + 6) * p2 + (6 * u - 2) * m2) / (dt * dt)
    return value, dvalue, d2value


def spline(keys, t, times):
    """Value, velocity and acceleration of a Catmull-Rom spline through `keys` (K, D) at time `t`."""
    keys = np.asarray(keys, dtype=float)
    i, u, dt = _segment(times, t)
    p1, p2 = keys[i], keys[i + 1]
    p0 = keys[i - 1] if i - 1 >= 0 else p1
    p3 = keys[i + 2] if i + 2 < len(times) else p2
    return _hermite(p0, p1, p2, p3, u, dt)


def quat_mul(a, b):
    w1, v1, w2, v2 = a[0], a[1:], b[0], b[1:]
    return np.r_[w1 * w2 - v1 @ v2, w1 * v2 + w2 * v1 + np.cross(v1, v2)]


def quat_from_rotvec(r):
    angle = float(np.linalg.norm(r))
    if angle < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = r / angle
    return np.r_[np.cos(angle / 2), np.sin(angle / 2) * axis]


def quat_exp_scale(r, scale):
    """Rotation by `scale` times the rotation vector `r`."""
    return quat_from_rotvec(np.asarray(r, dtype=float) * scale)


def quat_rotvec(q):
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    v = q[1:]
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.zeros(3)
    return v / n * (2.0 * np.arctan2(n, q[0]))


def quat_slerp(q0, q1, u):
    q0 = np.asarray(q0, float) / np.linalg.norm(q0)
    q1 = np.asarray(q1, float) / np.linalg.norm(q1)
    dot = float(q0 @ q1)
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        out = q0 + u * (q1 - q0)
        return out / np.linalg.norm(out)
    theta = np.arccos(np.clip(dot, -1, 1))
    return (np.sin((1 - u) * theta) * q0 + np.sin(u * theta) * q1) / np.sin(theta)


def quat_at(keys, t, times):
    i, u, _ = _segment(times, t)
    return quat_slerp(keys[i], keys[i + 1], min(max(u, 0.0), 1.0))


class Plan:
    """A retargeting plan: per side a 30 Hz wrist trajectory (7) and finger joints (22)."""

    def __init__(self, path):
        data = np.load(path)
        self.time = data["time_s"]
        self.hands = {}
        for side in ("left", "right"):
            self.hands[side] = {"wrist": data[f"{side}_wrist"], "joints": data[f"{side}_joints"],
                                "joint_names": [str(n) for n in data[f"{side}_joint_names"]]}
        self.object_reference = ({str(name): np.asarray(data[f"object_reference_{name}"])
                                  for name in data["object_reference_names"]}
                                 if "object_reference_names" in data else {})

    def sample_state(self, side, t):
        """Reference wrist position, velocity, acceleration, orientation, body rate and finger joints."""
        hand = self.hands[side]
        pos, vel, acc = spline(hand["wrist"][:, :3], t, self.time)
        joints, joint_vel, _ = spline(hand["joints"], t, self.time)
        quat = quat_at(hand["wrist"][:, 3:], t, self.time)
        quat_next = quat_at(hand["wrist"][:, 3:], min(t + 1e-3, self.time[-1]), self.time)
        omega = quat_rotvec(quat_mul(np.r_[quat[0], -quat[1:]], quat_next)) / 1e-3
        return {"position": pos, "velocity": vel, "acceleration": acc, "orientation": quat,
                "body_rate": omega, "joints": joints, "joint_velocity": joint_vel}

    def object_ref(self, name, t):
        keys = self.object_reference.get(name)
        if keys is None:
            keys = self.object_reference[name[len("object_"):] if name.startswith("object_") else "object_" + name]
        return spline(np.asarray(keys)[:, :3], t, self.time)[0]
