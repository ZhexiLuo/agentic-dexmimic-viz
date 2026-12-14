"""Continuous-time sampling of the precomputed retargeting plan (wrist poses and finger angles)."""

import numpy as np


def slerp_wxyz(a, b, fraction):
    """Shortest-arc spherical interpolation of two unit wxyz quaternions."""
    a = np.asarray(a, dtype=float) / np.linalg.norm(a)
    b = np.asarray(b, dtype=float) / np.linalg.norm(b)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b, dot = -b, -dot
    if dot > 0.9995:
        result = (1 - fraction) * a + fraction * b
        return result / np.linalg.norm(result)
    angle = np.arccos(np.clip(dot, -1.0, 1.0))
    return (np.sin((1 - fraction) * angle) * a + np.sin(fraction * angle) * b) / np.sin(angle)


class Plan:
    """Per-reference-frame wrist poses and finger angles of both hands, sampled continuously."""

    def __init__(self, data):
        self.time = np.asarray(data["time_s"], dtype=float)
        self.wrist = {side: np.asarray(data[f"wrist_{side}"], dtype=float) for side in ("left", "right")}
        self.fingers = {side: np.asarray(data[f"fingers_{side}"], dtype=float) for side in ("left", "right")}
        self.joint_names = {side: [str(n) for n in data[f"finger_names_{side}"]] for side in ("left", "right")}
        self.duration = float(self.time[-1])

    def _index(self, t):
        t = np.clip(t, self.time[0], self.time[-1])
        i = int(np.searchsorted(self.time, t, side="right") - 1)
        i = min(max(i, 0), len(self.time) - 2)
        fraction = (t - self.time[i]) / (self.time[i + 1] - self.time[i])
        return i, float(np.clip(fraction, 0.0, 1.0))

    def sample_fingers(self, side, t):
        i, f = self._index(t)
        return (1 - f) * self.fingers[side][i] + f * self.fingers[side][i + 1]

    def sample_wrist(self, side, t):
        i, f = self._index(t)
        a, b = self.wrist[side][i], self.wrist[side][i + 1]
        return np.concatenate([(1 - f) * a[:3] + f * b[:3], slerp_wxyz(a[3:], b[3:], f)])


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _log(q):
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    s = np.linalg.norm(q[1:])
    return np.zeros(3) if s < 1e-12 else q[1:] / s * 2.0 * np.arctan2(s, q[0])


def _exp(v):
    angle = np.linalg.norm(v)
    if angle < 1e-12:
        return np.r_[1.0, 0.5 * v]
    return np.r_[np.cos(angle / 2), np.sin(angle / 2) * v / angle]


def feedforward_wrist(plan, side, t, *, tau_v=0.208, tau_a=0.0108, rot_tau_v=0.2035, rot_tau_a=0.0104,
                      delay=0.025, h=1.0 / 30.0):
    """Wrist target that makes the critically damped pose servo track the plan (spring-damper inverse).

    For m x'' = kp (u - x) - kd x', u = x_ref + (kd/kp) x_ref' + (m/kp) x_ref'' tracks x_ref exactly;
    the same holds for the rotation with inertia I. `delay` absorbs the zero-order hold and action delay.
    """
    s = t + delay
    a, b, c = plan.sample_wrist(side, s - h), plan.sample_wrist(side, s), plan.sample_wrist(side, s + h)
    velocity = (c[:3] - a[:3]) / (2 * h)
    acceleration = (c[:3] - 2 * b[:3] + a[:3]) / (h * h)
    position = b[:3] + tau_v * velocity + tau_a * acceleration
    w_minus = _log(_quat_mul(b[3:], a[3:] * np.array([1, -1, -1, -1]))) / h
    w_plus = _log(_quat_mul(c[3:], b[3:] * np.array([1, -1, -1, -1]))) / h
    omega = 0.5 * (w_minus + w_plus)
    alpha = (w_plus - w_minus) / h
    rotation = _quat_mul(_exp(rot_tau_v * omega + rot_tau_a * alpha), b[3:])
    return np.concatenate([position, rotation / np.linalg.norm(rotation)])
