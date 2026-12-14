import mujoco as mj
import numpy as np
from grasp import fit_grasp, squeeze
from plan import BODIES, MANO, quat, rot, smooth
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R


def approach(work, grasp: np.ndarray) -> np.ndarray:
    m, d, p, r, h, ids, q = work
    raw = q.copy()
    for side in [0, 1]:
        for k in range(30, 111):
            w = np.interp(k, [27, 35, 90, 106], [0, 1, 1, 0])
            if side == 0:
                raw[k, side, :3] += np.array([0.024, 0.0, 0.003]) * np.interp(
                    k, [33, 39, 51, 58, 80, 90], [0, 1, 1, 0, 0, 0]
                )
                continue
            g = grasp.copy()
            alpha = np.interp(k, [34, 39, 42, 46], [1, 0.45, 0, 0])
            g[:3] += np.array([0.003, 0.005, 0.054]) * alpha
            g[7:12] += np.array([0.50, -0.24, 0.5, 0.03, 0.33]) * np.interp(k, [32, 38, 43], [1, 1, 0])
            g[[12, 16, 20, 25]] -= 0.19 * alpha
            g[[14, 18, 22, 27]] -= 0.37 * alpha
            g[:3] += np.array([0.008, 0.006, 0.021]) * np.interp(k, [44, 54, 90], [0, 1, 1])
            g[:3] = r[k].apply(g[:3]) + p[k]
            g[3:7] = quat(r[k] * rot(g[3:7]))
            if raw[k, side, 3:7] @ g[3:7] < 0:
                g[3:7] *= -1
            raw[k, side] = (1 - w) * raw[k, side] + w * g
    raw[:, :, 3:7] /= np.linalg.norm(raw[:, :, 3:7], axis=2, keepdims=True)
    for k in range(27, 40):
        d.qpos[37:] = raw[k, 1]
        mj.mj_kinematics(m, d)
        err = (h[k, 1, 4::4] - d.xpos[ids[1, 4::4]]).mean(0)
        raw[k, 1, :3] += err * np.interp(k, [27, 33, 39], [1, 1, 0])
    return smooth(raw)


def grasp():
    orientation = R.from_rotvec([0.12, 0, 0]) * R.from_matrix([[0, 1, 0], [0, 0, -1], [-1, 0, 0]])
    return np.r_[
        [-0.132, 0.108, 0.064],
        quat(orientation),
        [1.5, -0.3, 0.2, 0, 0.75],
        [0.28, 0, 0.95, 0.65] * 3,
        [0, 0.28, 0, 0.95, 0.65],
    ]


def init_left():
    init = grasp()
    init[:3] = [-0.159, 0.104, -0.078]
    init[3:7] = quat(R.from_matrix([[0, -1, 0], [0, 0, -1], [1, 0, 0]]))
    return init


def left_grip(work):
    m, _d, p, r, h, ids, _q = work
    target = np.mean([(h[k, 0] - p[k]) @ r[k].as_matrix() for k in range(100, 152)], axis=0)
    target[:, 0] -= 0.008
    target[4] = [-0.151, 0.052, -0.018]
    target[20] = [-0.184, -0.074, -0.01]
    gl = fit_grasp(m, 0, ids[0], target, init_left())
    return gl


def transfer(work, g, gl) -> np.ndarray:
    _m, _d, p, r, _h, _ids, _q = work
    path = approach(work, g)
    raw = path[::10].copy()
    for k in range(80, 166):
        i = k
        w = np.interp(k, [80, 91, 153, 165], [0, 1, 1, 0])
        v = np.interp(k, [88, 95, 100], [1, 0.32, 0])
        l = gl.copy()
        l[:3] += np.array([-0.002, 0.006, -0.044]) * v + np.array([0.0, 0.009, 0.001])
        l[7:12] += np.array([0, -0.25, -0.48, 0, -0.56]) * v
        l[[12, 16, 20, 25]] -= 0.23 * v
        l[[14, 18, 22, 27]] -= 0.4 * v
        l[:3] = r[i].apply(l[:3]) + p[i]
        l[3:7] = quat(r[i] * rot(l[3:7]))
        if l[3:7] @ raw[k, 0, 3:7] < 0:
            l[3:7] *= -1
        raw[k, 0] = w * l + (1 - w) * raw[k, 0]
        if k <= 106:
            v = np.interp(k, [84, 93, 98, 104, 106], [0, 1, 1, 0, 0])
            raw[k, 1, :3] += r[i].apply([0, 0.004 * v, 0.035 * np.interp(k, [96, 103, 106], [0, 1, 0])])
            raw[k, 1, [20, 25]] -= 0.36 * v
            raw[k, 1, [22, 27]] -= 0.5 * v
    raw[:, :, 3:7] /= np.linalg.norm(raw[:, :, 3:7], axis=-1, keepdims=True)
    result = smooth(raw, 0.75)
    result[:770] = path[:770]
    result[:, 1, 7:] += (
        np.interp(np.arange(len(path)), [395, 425, 925, 980], [0, 1, 1, 0])[:, None]
        * (squeeze(g, 0.45) - g)[7:]
    )
    result[:, 0, 7:] += (
        np.interp(np.arange(len(path)), [960, 1000, 1500, 1620], [0, 1, 1, 0])[:, None]
        * (squeeze(gl, 0.6) - gl)[7:]
    )
    return result


def adjust(path, x, r) -> np.ndarray:
    # The search uses millimetres for wrist displacements and radians for fingers.
    t = np.arange(810, 1660)
    idx = t / 10
    s = path[810:1660]
    al = np.interp(idx, [82, 92, 99, 106, 115, 154, 165], [0, 1, 1, 1, 0.35, 0.35, 0])[:, None]
    press = np.interp(idx, [84, 91, 96, 100, 104], [0, 1, 1, 0.5, 0])[:, None]
    right = np.interp(idx, [88, 96, 99, 104, 109], [0, 0.7, 1, 1, 0])[:, None]
    y = idx.astype(int)
    s[:, 0, :3] += r[y].apply((al * x[:3] + press * x[3:6]) * 0.001)
    s[:, 0, 7:12] += al * x[6:11]
    s[:, 0, [12, 16, 20, 25]] += press * x[11]
    s[:, 0, [14, 18, 22, 27]] += press * x[12]
    s[:, 1, :3] += r[y].apply(right * x[13:16] * 0.001)
    s[:, 1, 7:12] += right * x[16:21]
    s[:, 1, [12, 16, 20, 25]] += right * x[21]
    s[:, 1, [14, 18, 22, 27]] += right * x[22]
    path[810:1660] = gaussian_filter1d(s, 4, axis=0, mode="nearest")
    path[810:1660, :, 3:7] /= np.linalg.norm(path[810:1660, :, 3:7], axis=2, keepdims=True)
    return path


def prepare(m, demo, q):
    p, rotation = demo.part_pose("bottom")
    r = rot(rotation)
    h = np.stack([demo.hands[s].joints_m[:, MANO] for s in ["left", "right"]], axis=1)
    ids = np.array([BODIES, BODIES + 34])
    work = m, mj.MjData(m), p, r, h, ids, q[::10]
    target = np.mean([(h[k, 1] - p[k]) @ r[k].as_matrix() for k in range(48, 90)], axis=0)
    g = fit_grasp(m, 1, ids[1], target, grasp())
    gl = left_grip(work)
    return work, transfer(work, g, gl)
