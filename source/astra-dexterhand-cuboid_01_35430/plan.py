from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R


def smooth(x, sigma=1.65):
    return gaussian_filter1d(x, sigma, axis=0, mode="nearest")


def transfer_thumb(v, time):
    # Fold past the short edge before opening on the opposite face.
    thumb_keys = [56, 61, 63, 66, 69, 72, 76, 98, 106, 112, 118, 124]
    thumb_angles = np.array(
        [
            v[56, 6:11],
            [1.56, -0.33, 1.20, -0.34, 1.25],
            [1.45, -0.349, 1.39, -0.349, 1.74],
            [0.55, -0.349, 1.39, -0.349, 1.74],
            [0.34, -0.32, 1.1, -0.25, 1.2],
            [0.5, -0.23, 0.94, -0.25, 0.66],
            [0.8, -0.15, 0.88, -0.29, 0.26],
            [0.82, -0.14, 0.9, -0.29, 0.3],
            [0.62, -0.14, 0.81, -0.17, 0.25],
            [0.21, -0.09, 0.68, 0.17, 0.13],
            [0, 0.02, 0.61, 0.33, 0.1],
            v[124, 6:11],
        ]
    )
    v[56:125, 6:11] = np.stack([np.interp(time[56:125], thumb_keys, col) for col in thumb_angles.T], 1)


def shape_motion(v):
    # The pulses are shared by all episodes. Their centers are reference frame indices.
    time = np.arange(len(v))
    transfer_thumb(v, time)

    def pulse(frame, width):
        return np.exp(-0.5 * ((time - frame) / width) ** 2)[:, None]

    shift = pulse(43, 2.9) * [0, -0.003, -0.002]
    shift += pulse(241, 3.5) * [-0.001, 0.001, -0.005] + pulse(345, 3.6) * [-0.0035, -0.002, 0.0023]
    tilt = pulse(65, 4) * [-0.08, -0.225, 0.15] + pulse(241, 4) * [0, 0.049, -0.015]
    shift += pulse(84, 5.5) * [0.004, -0.004, -0.003]
    shift += pulse(65, 4) * [0.001, 0, -0.003]
    shift += pulse(242, 3.7) * [0.0015, 0, 0.001]
    shift += np.clip((time - 325) / 12, 0, 1)[:, None] * [0.001, 0, -0.002]
    tilt += pulse(305, 6) * [0, -0.05, 0.02] + pulse(572, 6) * [0.014, -0.025, 0.055]
    v[:, 17:18] -= 0.15 * pulse(65, 4) + 0.105 * pulse(85, 6)
    shift += pulse(370, 5) * [-0.001, -0.001, 0.002]

    v[:, 12:13] -= 0.046 * pulse(241, 3.7)
    v[:, 25:26] -= 0.052 * pulse(242, 4.2)
    v[:, 17:18] -= 0.19 * pulse(241, 4.3)

    return shift, tilt


def trajectory(task):
    p, q = task.demo.part_pose("cuboid")
    v = np.load(Path(__file__).with_name("poses.npy"))
    r = R.from_quat(q, scalar_first=True)
    center = p + r.apply(v[:, 28:31] * 0.1)
    orientation = r * R.from_rotvec(v[:, 31:34])
    offset = v[:, :3] * 0.1
    grip = R.from_rotvec(v[:, 3:6]) * R.from_rotvec([0, 0, np.pi])
    shift, tilt = shape_motion(v)
    center += r.apply(shift)
    orientation = r * R.from_rotvec(tilt) * r.inv() * orientation
    wrist = smooth(center + orientation.apply(offset))
    raw = (orientation * grip).as_quat()
    signs = np.cumprod(np.r_[1, np.sign((raw[1:] * raw[:-1]).sum(1))])
    angle = R.from_quat(smooth(raw * signs[:, None]))
    fingers = v[:, 6:28].copy()
    fingers += np.gradient(fingers, 1 / 30, axis=0) * 0.05
    fingers[:, [10, 14]] += [0.065, -0.065]
    # Invert the wrist spring-damper at the smoothed trajectory.
    omega = (angle[1:] * angle[:-1].inv()).as_rotvec() * 30
    omega = np.vstack((omega[0], 0.5 * (omega[1:] + omega[:-1]), omega[-1]))
    torque = 0.21 * np.gradient(omega, 1 / 30, axis=0) + 4.07 * omega
    velocity = np.gradient(wrist, 1 / 30, axis=0)
    force = 3.25 * np.gradient(velocity, 1 / 30, axis=0) + 62.43 * velocity
    force[:, 2] += 0.59
    target = wrist + force / 300
    aim = (
        R.from_rotvec(torque / np.maximum(20, np.linalg.norm(torque, axis=1, keepdims=True) / 2.55)) * angle
    )

    return center, orientation, target, aim, fingers, offset, grip, v[0, 6:28]
