"""Small quaternion helpers (wxyz)."""
import numpy as np


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_log(q):
    """Rotation vector of q (shortest arc)."""
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    s = np.linalg.norm(q[1:])
    if s < 1e-12:
        return 2 * q[1:]
    return 2 * np.arctan2(s, q[0]) * q[1:] / s


def quat_exp(v):
    a = np.linalg.norm(v)
    if a < 1e-12:
        return np.array([1.0, *(0.5 * v)])
    return np.r_[np.cos(a / 2), np.sin(a / 2) * v / a]


def slerp_series(q0, q1, a):
    if np.dot(q0, q1) < 0:
        q1 = -q1
    d = quat_log(quat_mul(q1, quat_conj(q0)))
    return quat_mul(quat_exp(a * d), q0)
