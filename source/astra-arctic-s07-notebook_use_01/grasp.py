import numpy as np
from scipy.interpolate import PchipInterpolator

from plan import rotation


def adjust(task, path: np.ndarray, params: np.ndarray) -> np.ndarray:
    frames = np.arange(len(path))
    poses = path.copy()
    matrices = rotation(task.demo.part_pose("bottom")[1]).as_matrix()
    delta = PchipInterpolator([0, 26, 43, 55, 66, 78, 102, 708],
                              np.vstack([np.zeros((2, 10)), params.reshape(4, 10), np.zeros((2, 10))]))(frames)
    poses[:, :, :3] += delta[:, :6].reshape(-1, 2, 3) @ matrices.transpose(0, 2, 1) / 1000
    poses[:, :, 12] += delta[:, 6:8] / 100
    poses[:, :, 14] += delta[:, 8:10] / 100
    return poses
