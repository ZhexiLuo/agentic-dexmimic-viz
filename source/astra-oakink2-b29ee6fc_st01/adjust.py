import numpy as np
from ik import quat, rot
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation


def correction(path, demo):
    f = np.arange(len(path))
    p = demo.part_pose("s10021")[0] * 1000
    u = path[:, 0]
    keys = np.array(
        [
            [75, 0, 0, 0, 0, 0, 0],
            [94, 0, 0, 0, 0, 0, 0],
            [118, 4, -2, 9, 1, 5, 1],
            [150, 7, -3, 12, 1, 4, 0],
            [180, 12, -6, 14, -2, 6, 0],
            [205, 13, -8, 10, -4, 8, 4],
            [235, 13, -9, 4, -8, 11, 6],
            [265, 17, -11, -5, -9, 10, 16],
            [290, 20, -10, -8, -8, 11, 24],
            [305, 20, -10, -7, -8, 11, 22],
            [327, 12, -8, 7, -13, 9, 8],
            [353, 14, 1, 14, -9, 7, 6],
            [380, 15, 2, 18, -10, 6, 4],
            [405, 17, 1, 19, -11, 6, 4],
            [430, 17, 1, 19, -11, 9, 4],
            [450, 17, 1, 19, -11, 9, 4],
            [466, 17, 1, 22, -17, 25, 6],
        ]
    )
    shifts = PchipInterpolator(keys[:, 0], keys[:, 1:])(np.maximum(f, 75))
    r = Rotation.from_rotvec(shifts[:, :3], degrees=True)
    u[:, :3] = p + shifts[:, 3:] + r.apply(u[:, :3] - p)
    u[:, 3:6] = (r * Rotation.from_rotvec(u[:, 3:6])).as_rotvec()
    return path


def fingers(target):
    f = np.arange(len(target))
    weight = np.interp(
        f, [0, 203, 235, 273, 305, 330, 355, 466], [0, 0, 0.52, 1, 1, 0.46, 0, 0]
    )
    changes = np.array([0.18, -0.27, -0.38, 0, 0, -0.40, 0.38, -0.49, -0.19])
    target[:, 0, 7:16] += changes * weight[:, None]
    release = np.interp(f, [0, 392, 420, 450, 466], [0, 0, 0.5, 0.65, 1])
    target[:, 0, 12:16] += release[:, None] * [0.34, -0.06, -0.25, -0.12]
    target[:, 0, 24:] += (
        np.array([0.21, 0.07, 0.09, 0, 0])
        * np.interp(f, [0, 122, 200, 350, 390, 466], [0, 0, 1, 1, 0.55, 0.55])[:, None]
    )


def correct(x, ctrl):
    t1 = np.arange(len(ctrl)) / 10
    weights = np.stack(
        [
            np.interp(t1, [0, 31, 58, 82], [0, 1, 1, 0]),
            np.interp(t1, [0, 58, 82], [0, 0, 1]),
        ],
        axis=-1,
    )
    width = len(x) // 2
    delta = weights @ x.reshape(2, width)
    u = ctrl.copy()
    u[:, 0, :3] += delta[:, :3] * 0.001
    u[:, 0, 3:7] = quat(
        Rotation.from_rotvec(delta[:, 3:6], degrees=True) * rot(u[:, 0, 3:7])
    )
    u[:, 0, 7:] += delta[:, 6:] * 0.01
    return u
