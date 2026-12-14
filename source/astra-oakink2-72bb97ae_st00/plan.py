from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

from ik import Hand, TIPS, rotation, quat


def constraints(hand: Hand, a: np.ndarray, b: np.ndarray, grip: bool = False):
    m, d = hand.model, hand.d
    mj.mj_fwdPosition(m, d)
    rows, errors = [], []
    tmp = np.zeros((3, m.nv))
    best = {}
    for c in d.contact:
        i, j = m.geom_bodyid[c.geom]
        if j < hand.ids[0] and i < hand.ids[0]:
            continue
        key = (i, j)
        if key not in best or c.dist < best[key].dist:
            best[key] = c
    for (i, j), c in best.items():
        gap = 0.0006 if i > 2 else 0.002
        if grip and i == 2:
            gap = -0.00015
        if c.dist >= gap:
            continue
        mj.mj_jac(m, d, tmp, None, c.pos, j)
        row = c.frame[:3] @ tmp[:, hand.cols]
        mj.mj_jac(m, d, tmp, None, c.pos, i)
        row -= c.frame[:3] @ tmp[:, hand.cols]
        rows.append(row * 8)
        errors.append(8 * (gap - c.dist))
    if grip:
        for k in TIPS[:4]:
            i = hand.ids[k] - 2
            if (2, i) in best:
                c = best[2, i]
                mj.mj_jac(m, d, tmp, None, c.pos, i)
                rows.append(7 * c.frame[:3] @ tmp[:, hand.cols])
                errors.append(-7 * c.dist)
    if rows:
        return np.vstack([a, rows]), np.r_[b, errors]
    return a, b


def grasp(h: Hand, local: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Fit in bottle coordinates one metre above the floor, away from the table.
    ref = local[170:685].mean(0)
    ref[TIPS] = (
        np.array([[26, 27, 0], [-16, -35, 13], [-17, -35, -9], [-25, -30, -28], [-61, -12, -43]]) * 0.001
    )
    h.d.qpos[7:14] = [0, 0, 1, 1, 0, 0, 0]
    ref[:, 2] += 1
    h.model.geom_margin[:] = 0.004
    seed = h.fit(ref, h.align(ref), 20)

    def contact(*args):
        return constraints(*args, grip=True)

    q = h.fit(ref, seed, 60, 2.0, contact)
    h.q[:] = q
    mj.mj_fwdPosition(h.model, h.d)
    j = np.zeros((3, h.model.nv))
    squeeze = np.zeros(22)
    # Map inward normal loads to joint target offsets through the finger springs.
    for k, force in zip(TIPS[:4], [5.4, 1.8, 1.8, 1.8]):
        bid = h.ids[k] - 2
        cs = [c for c in h.d.contact if tuple(h.model.geom_bodyid[c.geom]) == (2, bid)]
        if cs:
            c = min(cs, key=lambda c: c.dist)
            mj.mj_jac(h.model, h.d, j, None, c.pos, bid)
            squeeze -= force * (c.frame[:3] @ j[:, h.cols][:, 6:])
    q[2] -= 1
    h.model.geom_margin[:] = 0.0
    return q, squeeze / h.model.actuator_gainprm[22:, 0]


def world(q: np.ndarray, p: np.ndarray, r: R) -> np.ndarray:
    return np.r_[p + r.apply(q[:3]), quat(r * rotation(q[3:7])), q[7:]]


def mix(a: np.ndarray, b: np.ndarray, u: float) -> np.ndarray:
    b = b.copy()
    if a[3:7] @ b[3:7] < 0:
        b[3:7] *= -1
    x = (1 - u) * a + u * b
    x[3:7] /= np.linalg.norm(x[3:7])
    return x


def left_plan(h: Hand) -> np.ndarray:
    h.model.geom_margin[:] = 0.002
    ref = h.ref.mean(0) + [-0.006, -0.003, 0.004]
    x = h.fit(ref, h.align(ref), 25)
    x = h.fit(ref, x, 40, 2.0, constraints)
    h.model.geom_margin[:] = 0.0
    path = np.tile(x, (len(h.ref), 1))
    path[:, :3] += 0.5 * (h.ref[:, 0] - ref[0] - [0.006, 0.003, -0.004])
    # Rest the thumb and index on the mug handle throughout the pour.
    closure = np.interp(np.arange(len(path)), [5, 65, 675, 730], [0, 1, 1, 0])
    path[:, 11] += 0.22 * closure
    path[:, 14] += 0.075 * closure
    return path


def right_plan(h: Hand, p: np.ndarray, r: R) -> np.ndarray:
    local = np.einsum("tij,tni->tnj", r.as_matrix(), h.ref - p[:, None])
    q, squeeze = grasp(h, local)
    path = np.array([world(q, x, y) for x, y in zip(p, r)])
    h.d.qpos[7:14] = np.r_[p[0], quat(r[0])]
    h.model.geom_margin[:] = 0.002
    prev = h.fit(h.ref[0] + [0, 0, 0.018], h.align(h.ref[0]), 30)
    for i in range(146):
        ref = h.ref[i].copy()
        ref[:, 2] += np.interp(i, [0, 50, 85, 120, 145], [0.016, 0.016, 0.006, 0.004, 0.003])
        prev = h.fit(ref, prev, 8 if i == 0 else 4, 2.0, constraints)
        path[i] = mix(prev, path[i], np.clip((i - 128) / 18, 0, 1))
    h.d.qpos[7:14] = np.r_[p[-1], quat(r[-1])]
    prev = path[699]
    for i in range(700, len(p)):
        goal = h.ref[i].copy()
        # Clear the thumb before retracting to avoid spinning the bottle.
        goal[4] += r[-1].apply([0.011, 0.014, 0]) * np.interp(i, [700, 705, 718, 727], [0, 1, 1, 0])
        prev = h.fit(goal, prev, 6, 2.0, constraints)
        path[i] = mix(path[i], prev, min(1, (i - 700) / 10))
    h.model.geom_margin[:] = 0.0
    t = np.arange(len(p))
    path[:, 7:] += squeeze * np.interp(t, [145, 155, 693, 701], [0, 1, 1, 0])[:, None]
    path[:, 2] += np.interp(
        t,
        [145, 164, 226, 265, 600, 650, 689, 695, 704],
        [0, 0.003, 0.006, 0.015, 0.015, 0.008, 0.004, 0, 0],
    )
    return path


def servo(path: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = path.copy()
    x[1:, 3:7] *= np.cumprod(np.sign(np.sum(path[1:, 3:7] * path[:-1, 3:7], axis=1)))[:, None]
    x = gaussian_filter1d(x, 2.0, axis=0, mode="nearest")
    start = x[0].copy()
    start[3:7] /= np.linalg.norm(start[3:7])
    r = rotation(x[:, 3:7])
    v = np.gradient(x, axis=0) * 30
    w = (r[1:] * r[:-1].inv()).as_rotvec() * 30
    w = np.vstack([w, w[-1]])
    w = 0.5 * (w + np.vstack([w[0], w[:-1]]))
    # Invert the nominal damped wrist response with a small lead for action delay.
    x[:, :3] += 0.234 * v[:, :3] + 0.016 * np.gradient(v[:, :3], axis=0) * 30
    x[:, 3:7] = quat(R.from_rotvec(0.229 * w + 0.016 * np.gradient(w, axis=0) * 30) * r)
    x[:, 7:] += 0.064 * v[:, 7:]
    return start, x


def plan(task_path: Path) -> tuple[np.ndarray, np.ndarray]:
    task = h2r_io.load_task(task_path)
    m = mj.MjModel.from_xml_path(str(task_path / "scene.xml"))
    left, right = [Hand(task, m, s) for s in task.hand_sides]
    p, q = task.demo.part_pose(task.demo.part_order[1])
    l0, l = servo(left_plan(left))
    r0, r = servo(right_plan(right, p, rotation(q)))
    return np.r_[l0, r0], np.c_[l, r]
