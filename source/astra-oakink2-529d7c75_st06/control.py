import mujoco as mj
import numpy as np
from grasp import R, points, quat, rotation
from plan import build

LIFT = [6.0, 0.98, 0.08, 0.13, -2.74, 0.145, 2.8, 0, -0.0096, -0.009]
CARRY = [
    9.948409052878104,
    0.15402019815193785,
    0.2721159442010498,
    1.442893028343561,
    -1.463256518946265,
    -3.6553013736749973,
    0.7976657294967859,
    0.0429379251928797,
    -0.06291889045883291,
    -0.410464560971254,
    1.4019949017260718,
    0.9535762519646926,
]
APPROACH = np.array(
    [
        0.085,
        -0.097,
        -0.016,
        0,
        -0.011,
        0.041,
        -0.166,
        0.053,
        0.042,
        -0.053,
        -0.118,
        -0.022,
        -0.006,
        -0.108,
        -0.045,
        -0.092,
        -0.042,
        -0.043,
        -0.117,
        0.015,
        -0.096,
        -0.015,
    ]
)


def compliance(m, q):
    d = mj.MjData(m)
    d.qpos[44:] = q
    mj.mj_forward(m, d)
    jac = np.empty((3, m.nv))
    J = []
    for i, w in zip(points(m)[4::4], [1, -1, -1, -1, -1]):
        mj.mj_jac(m, d, jac, None, d.xpos[i] + [0, 0, 0.008], i)
        J.append(w * jac[:, -22:] / m.actuator_gainprm[-22:, 0])
    return np.array(J)


def lift(m, q, cmd, J, v):
    force, thumb, mid, ring, px, py, z, _, tilt, bz = v
    new = cmd.copy()
    f = np.arange(len(cmd)) / 10
    ramp = np.interp(
        f,
        [0, 7, 16, 30, 45, 68, 85, 115, 185, 207],
        [0, 0, 0.65, 1.26, 1.38, 1.2, 1, 0.78, 0.78, 0.6],
    )
    shift = np.interp(f, [0, 63, 90], [1, 1, 0])
    weights = np.array([thumb, 0, mid, ring, 1 - mid - ring]) + shift[:, None] * [
        0.12,
        0,
        0.17,
        0.17,
        -0.34,
    ]
    delta = weights @ (J[:, 0] + py * J[:, 1])
    new[:, 7:] = (cmd[:, 7:] + (force * ramp[:, None]) * delta).clip(
        *m.actuator_ctrlrange[-22:].T
    )
    new[:, 0] += px * 0.001 * ramp
    new[:, 2] += z * 0.001 * ramp
    new[:, 2] += np.interp(f, [0, 57, 71, 82, 95], [0, 0, 0.012, 0.006, 0])
    new[:, 3:7] = quat(
        R.from_rotvec(ramp[:, None] * [tilt, 0, bz]) * rotation(new[:, 3:7])
    )
    start = q.copy()
    start[7:] += 0.75 * APPROACH
    new[:, 7:] += (start[7:] - q[7:]) * np.maximum(
        1 - np.arange(len(cmd))[:, None] / 60, 0
    )
    new[:, 7:] = new[:, 7:].clip(*m.actuator_ctrlrange[-22:].T)
    return start, new


def carry(m, basecmd, J, v):
    force, mid, ring, thumb, px, py, pz, tilt, yaw, early, off, rel = v
    a = basecmd.copy()
    f = np.arange(len(a)) / 10
    ramp = np.interp(
        f, [0, 85, 100, 117, 132, 177, 196, 210], [0, 0, early, 1, 1, 1, rel, 0]
    )
    delta = np.array([thumb, 0, mid, ring, 1 - mid - ring]) @ (J[:, 0] - 0.14 * J[:, 1])
    a[:, 7:] = (a[:, 7:] + (force * ramp[:, None]) * delta).clip(
        *m.actuator_ctrlrange[-22:].T
    )
    portion = np.interp(
        f, [0, 73, 96, 128, 151, 178, 205, 220], [0, 0, 1, 1, 0, 0, 0, 0]
    )
    a[:, :3] += np.c_[px * portion, py * portion, pz * ramp + off * portion] * 0.001
    dr = R.from_rotvec(np.c_[np.zeros(len(f)), tilt * ramp, yaw * portion])
    a[:, 3:7] = quat(dr * rotation(a[:, 3:7]))
    return a


def plan(task):
    q, cmd = build(task)
    m = mj.MjModel.from_xml_path(str(task.scene_xml))
    J = compliance(m, q)
    start, cmd = lift(m, q, cmd, J, LIFT)
    cmd = carry(m, cmd, J, CARRY)
    f = np.arange(len(cmd)) / 10
    lead = np.interp(f, [0, 118, 141, 155, 173, 189, 210], [0, 0, 0.5, 1, 1, 0.45, 0])
    cmd[:, :3] += lead[:, None] * [0.012, 0.009, 0.004]
    cmd[:, 3:7] = quat(
        R.from_rotvec(lead[:, None] * [-0.023, 0.041, -0.022]) * rotation(cmd[:, 3:7])
    )
    return start, cmd
