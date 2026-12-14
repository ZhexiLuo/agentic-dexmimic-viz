"""Pose tracking with cooperative grasp feedback."""

import numpy as np
from plan import quat, rotation
from scipy.spatial.transform import Rotation


def control(q, cmd, path, tick, robot, pose, lag=4):
    k = min(tick + 3, len(cmd) - 1)
    past = max(tick - lag, 0)
    f = past / 10
    grip = np.interp(f, [48, 58, 550, 565], [0, 1, 1, 0])
    ref = path[round(f)]
    err = ref[:3] - pose[:3]
    angle = (rotation(ref[3:7]) * rotation(pose[3:7]).inv()).as_rotvec()
    target = cmd[k].copy()
    for h, b in enumerate([0, 29]):
        r = slice(b + 3, b + 7)
        xyz = slice(b, b + 3)
        dp = q[past, xyz] - robot[xyz]
        dr = (rotation(q[past, r]) * rotation(robot[r]).inv()).as_rotvec()
        offset = q[past, xyz] - ref[:3]
        corr = err + np.cross(angle, offset) * 0.65
        carry = (
            np.interp(
                f,
                [0, 105, 115, 132, 139, 189, 201, 637],
                [0.45, 0.45, 0, 0, 1, 1, 0.5, 0.5],
            )
            if h
            else np.interp(f, [0, 128, 140, 184, 193, 637], [1, 1, 0, 0, 1, 1])
        )
        target[xyz] += 1.85 * dp + grip * carry * np.clip(1.25 * corr, -0.048, 0.048)
        target[r] = quat(
            Rotation.from_rotvec(
                1.1 * dr + grip * carry * np.clip(angle, -0.32, 0.32) * 0.65
            )
            * rotation(target[r])
        )
    return target
