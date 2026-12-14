import numpy as np
from plan import quat, rot
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Slerp


def support(q, work):
    _m, _d, p, r, _h, _ids, _raw = work
    frames = np.arange(len(q)) / 10
    for idx, keys, values in [
        (
            1,
            [14, 20, 25, 30, 34, 36, 39, 42, 45],
            [
                [0, 0, 0],
                [-3, 4, 5],
                [-2, 2, 6],
                [0, 0, 0],
                [-8, 4, 4],
                [-9, 5, 6],
                [-3, 1, 2],
                [0, 0, 0],
                [0, 0, 0],
            ],
        ),
        (0, [78, 83, 86, 89, 92], [[0, 0, 0], [15, 6, -3], [14, 6, 0], [8, 3, 3], [0, 0, 0]]),
    ]:
        delta = np.stack([np.interp(frames, keys, a) for a in np.array(values).T], axis=1)
        q[:, idx, :3] += gaussian_filter1d(delta, 6, axis=0) * 0.001
    tick = np.arange(1420, 2911)
    f = tick / 10
    weight = np.interp(f, [142, 150, 272, 291], [0, 1, 1, 0])[:, None]
    rb = Slerp(np.arange(len(r)), r)(f)
    pb = np.stack([np.interp(f, np.arange(len(p)), a) for a in p.T], axis=1)
    hand = q[tick, 0]
    origin = q[1410, 0]
    local_r = r[141].inv() * rot(origin[3:7])
    local_p = r[141].inv().apply(origin[:3] - p[141])
    hold = np.tile(origin, (len(tick), 1))
    hold[:, :3] = pb + rb.apply(local_p)
    hold[:, 3:7] = quat(rb * local_r)
    hold[:, 3:7] *= np.sign((hand[:, 3:7] * hold[:, 3:7]).sum(1, keepdims=True))
    blend = hand * (1 - weight) + weight * hold
    blend[:, 3:7] *= np.cumprod(np.sign((blend[:, 3:7] * np.roll(blend[:, 3:7], 1, axis=0)).sum(1)))[
        :, None
    ]
    blend = gaussian_filter1d(blend, 6, axis=0, mode="nearest")
    shift = np.interp(f, [158, 185, 265, 280], [0, 0.12, 0.12, 0])[:, None]
    blend[:, :3] += shift * (hand[:, :3] - blend[:, :3])
    blend[:, 3:7] /= np.linalg.norm(blend[:, 3:7], axis=1, keepdims=True)
    q[tick, 0] = blend
    return q
