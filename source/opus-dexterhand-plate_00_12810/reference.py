"""Plan post-processing and the time-indexed feedforward reference used by the controller."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp


def smooth_plan(wrist, fingers, sigma_frames=1.0):
    """Gaussian smoothing in time (positions, finger angles, quaternions via sign-aligned averaging)."""
    if sigma_frames <= 0:
        return wrist.copy(), fingers.copy()
    w = wrist.copy()
    q = w[:, 3:].copy()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    w[:, :3] = gaussian_filter1d(w[:, :3], sigma_frames, axis=0, mode="nearest")
    q = gaussian_filter1d(q, sigma_frames, axis=0, mode="nearest")
    w[:, 3:] = q / np.linalg.norm(q, axis=1, keepdims=True)
    f = gaussian_filter1d(fingers, sigma_frames, axis=0, mode="nearest")
    return w, f


class Reference:
    """Continuous-time wrist pose / finger reference with the derivatives needed for servo feedforward."""

    def __init__(self, time_s, wrist, fingers):
        self.t = np.asarray(time_s, dtype=float)
        self.wrist = np.asarray(wrist, dtype=float)
        self.fingers = np.asarray(fingers, dtype=float)
        dt = self.t[1] - self.t[0]
        self.rot = Rotation.from_quat(self.wrist[:, 3:], scalar_first=True)
        self.slerp = Slerp(self.t, self.rot)
        self.vel = np.gradient(self.wrist[:, :3], dt, axis=0)
        self.acc = np.gradient(self.vel, dt, axis=0)
        # world-frame angular velocity / acceleration (central differences)
        rv = (self.rot[1:] * self.rot[:-1].inv()).as_rotvec() / dt
        omega = np.zeros((len(self.t), 3))
        omega[1:-1] = 0.5 * (rv[1:] + rv[:-1])
        omega[0], omega[-1] = rv[0], rv[-1]
        self.omega = gaussian_filter1d(omega, 1.0, axis=0, mode="nearest")
        self.alpha = np.gradient(self.omega, dt, axis=0)
        self.fvel = np.gradient(self.fingers, dt, axis=0)

    def _interp(self, arr, t):
        t = np.clip(t, self.t[0], self.t[-1])
        return np.stack([np.interp(t, self.t, arr[:, k]) for k in range(arr.shape[1])], axis=-1)

    def sample(self, t):
        tc = float(np.clip(t, self.t[0], self.t[-1]))
        pos = self._interp(self.wrist[:, :3], tc)
        rot = self.slerp([tc])[0]
        return (pos, rot, self._interp(self.vel, tc), self._interp(self.acc, tc),
                self._interp(self.omega, tc), self._interp(self.alpha, tc),
                self._interp(self.fingers, tc), self._interp(self.fvel, tc))
