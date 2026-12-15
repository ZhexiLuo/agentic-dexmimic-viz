import numpy as np
from scipy.spatial.transform import Rotation as R


def carry(q, a, rot, start, end, params):
    squeeze, vertical, forward, pitch, tuck, bend, thumb, drift, lateral, rise = params
    t = np.arange(len(q))
    alpha = np.clip(np.minimum((t - start) / 6, (end - t) / 6), 0, 1)
    beta = np.clip(np.minimum((t - start - 4) / 6, (end - t) / 6), 0, 1)
    for j, sign in enumerate([1, -1]):
        basis = rot.as_matrix()
        a[:, j, :3] += (
            alpha[:, None]
            * (basis[:, :, 0] * (-sign * squeeze) + basis[:, :, 1] * forward)
            / 300
        )
        a[:, j, 2] += beta * vertical / 300
        offset = (
            basis[:, :, 0] * (-sign * lateral)
            + basis[:, :, 1] * drift
            + basis[:, :, 2] * rise
        )
        q[:, j, :3] += alpha[:, None] * offset * 0.001
        a[:, j, :3] += alpha[:, None] * offset * 0.001
        w = R.from_rotvec(basis[:, :, 0] * (pitch * alpha / 20)[:, None])
        a[:, j, 3:7] = (w * R.from_quat(a[:, j, 3:7], scalar_first=True)).as_quat(
            scalar_first=True
        )
        a[:, j, [12, 16, 20, 25]] += alpha[:, None] * tuck
        a[:, j, [14, 18, 22, 27]] += alpha[:, None] * bend
        a[:, j, 7] += alpha * thumb


def phase(a, rot, times, commands):
    t = np.arange(len(a))
    profile = np.stack(
        [np.interp(t, times, row, left=0, right=0) for row in np.asarray(commands).T],
        axis=1,
    )
    for j, sign in enumerate([1, -1]):
        fx, fy, fz, curl = profile[:, j * 4 : j * 4 + 4].T
        a[:, j, :3] += (
            rot.apply(np.c_[-sign * fx, fy, np.zeros_like(fx)])
            + np.c_[fx * 0, fx * 0, fz]
        ) / 300
        a[:, j, [12, 16, 20, 25]] += curl[:, None] * 0.35
        a[:, j, [14, 18, 22, 27]] += curl[:, None]
        a[:, j, 7] += curl * 0.7


def adjust(task, m, q, a):
    from pathlib import Path

    r = R.from_quat(task.demo.part_pose("bottom")[1], scalar_first=True)
    rot = r * r[0].inv() * R.from_euler("z", 0.015)
    p0 = [11, 7, 4, 0.1, 0, 0.06, 0.12, 0, 5, -2]
    carry(q, a, rot, 51, 118, p0)
    carry(q, a, rot, 236, 261, p0)
    carry(q, a, rot, 350, 384, p0)
    carry(q, a, rot, 483, 615, p0)
    carry(q, a, rot, 750, 819, p0)
    for name, knots in [
        ("early", [108, 117, 128, 142, 155]),
        ("open", [156, 165, 175, 185, 195, 205, 218]),
    ]:
        phase(
            a,
            rot,
            knots,
            np.load(Path(__file__).with_name(name + ".npy")).reshape(-1, 8),
        )
    a[:, :, 7:] = np.clip(a[:, :, 7:], *m.actuator_ctrlrange[:22].T)
    phase(a, rot, np.arange(len(q)), np.load(Path(__file__).with_name("profile.npy")))
    a[:, :, 7:] = np.clip(a[:, :, 7:], *m.actuator_ctrlrange[:22].T)
    return q, a
