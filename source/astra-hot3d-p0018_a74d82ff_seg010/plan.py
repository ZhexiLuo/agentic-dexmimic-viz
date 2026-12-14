import numpy as np
from kinematics import matrix, quat
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


def rot(v):
    return Rotation.from_rotvec(v).as_matrix()


def log(r):
    return Rotation.from_matrix(r).as_rotvec()


def smooth(x, width):
    return gaussian_filter1d(x, width, axis=0, mode="nearest")


def ramp(t, start, end):
    a = np.clip((t - start) / (end - start), 0, 1)
    return a * a * (3 - 2 * a)


def mix(q, grip, w):
    out = q + (grip - q) * w[:, None]
    r = matrix(q[:, 3:7])
    out[:, 3:7] = quat(
        rot(log(matrix(grip[:, 3:7]) @ r.transpose(0, 2, 1)) * w[:, None]) @ r
    )
    return out


def sample(q, t, width):
    q = q.copy()
    q[1:, 3:7] *= np.cumprod(np.sign((q[1:, 3:7] * q[:-1, 3:7]).sum(1)))[:, None]
    s = CubicSpline(np.arange(len(q)), smooth(q, width))(t)
    s[:, 3:7] /= np.linalg.norm(s[:, 3:7], axis=1, keepdims=True)
    return s


def derivative(x):
    return np.gradient(x, axis=0) * 300
