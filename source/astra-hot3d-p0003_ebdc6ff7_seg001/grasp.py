"""Refine free-hand tracking with grasp pads and joint preload."""

import argparse
from pathlib import Path
import h2r_io
import numpy as np
import mujoco as mj
from plan import (
    Hand,
    TIPS,
    rotation,
    transform,
    blend,
    smooth,
    build,
    reference,
    Rotation,
)


def anchor(hand, ref, start, goals, steps=16, orient=None, reg=1.0):
    x = hand.init(ref) if start is None else start.copy()
    guess = x.copy()
    model = hand.m
    d = hand.d
    selected = TIPS[: len(goals)]
    weights = np.ones((21, 3))
    weights[TIPS] = 1.7
    weights[selected] = 0.65
    damping = np.array([0.28] * 3 + [0.019] * 3 + [0.005] * 22)
    for i in range(steps):
        points = hand.fk(x)
        for j, b, y in zip(hand.J, hand.ids, points):
            mj.mj_jac(model, d, j, None, y, b)
        J = hand.J[:, :, hand.vs]
        A = [(J * weights[:, :, None]).reshape(-1, 28)]
        v = [((ref - points) * weights).ravel()]
        for k, t in enumerate(selected):
            frac = 0.37
            w = 12
            A.append(w * ((1 - frac) * J[t] + frac * J[t - 1]))
            v.append(w * (goals[k] - (1 - frac) * points[t] - frac * points[t - 1]))
            if orient is not None:
                A.append(2 * (J[t] - J[t - 1]))
                v.append(2 * (orient[k] - points[t] + points[t - 1]))
        mj.mj_fwdPosition(model, d)
        for c in d.contact:
            if c.geom1 < 25:
                continue
            if c.geom1 == 25 and c.geom2 in [46, 48]:
                continue
            if c.geom1 == 26 and (
                c.geom2 in [90, 92, 100, 102, 110, 112]
                or c.geom2 in [36, 38, 46, 48, 56, 58, 66, 68, 78, 80]
            ):
                continue
            w = 6.0
            ja = np.zeros((3, model.nv))
            jb = np.zeros_like(ja)
            mj.mj_jac(model, d, ja, None, c.pos, model.geom_bodyid[c.geom1])
            mj.mj_jac(model, d, jb, None, c.pos, model.geom_bodyid[c.geom2])
            A.append((w * c.frame[:3] @ (jb - ja)[:, hand.vs])[None])
            v.append(np.array([w * (0.0003 - c.dist)]))
        A = np.vstack(A)
        b = np.concatenate(v)
        lhs = A.T @ A
        rhs = A.T @ b
        diff = np.r_[
            guess[:3] - x[:3],
            (rotation(x[3:7]).inv() * rotation(guess[3:7])).as_rotvec(),
            guess[7:] - x[7:],
        ]
        lhs.flat[::29] += damping**2 * (5 + reg)
        rhs += damping**2 * reg * diff
        move = np.linalg.solve(lhs, rhs)
        for _ in range(6):
            active = ((x[7:] <= hand.limits[0] + 1e-7) & (move[6:] < 0)) | (
                (x[7:] >= hand.limits[1] - 1e-7) & (move[6:] > 0)
            )
            if not active.any():
                break
            ids = np.where(active)[0] + 6
            lhs[ids, :] = 0
            lhs[ids, ids] = 1
            rhs[ids] = 0
            move = np.linalg.solve(lhs, rhs)
        hand.dq[hand.vs] = move
        mj.mj_integratePos(
            model, d.qpos, hand.dq, min(0.7, 0.3 / max(0.01, abs(move[3:]).max()))
        )
        x = d.qpos[hand.sl].copy()
        x[7:] = np.clip(x[7:], *hand.limits)
    return x


def pressure(hand, x, loads):
    pts = hand.fk(x)
    tau = np.zeros(22)
    for n, (i, f) in enumerate(zip(TIPS, loads)):
        j = hand.J[i]
        mj.mj_jac(
            hand.m, hand.d, j, None, pts[i] * 0.63 + pts[i - 1] * 0.37, hand.ids[i]
        )
        tau += f @ j[:, hand.vs][:, 6:]
    return tau / hand.m.actuator_gainprm[:22, 0]


def pickup(base, h, p, r, local, goals, force, refid=5):
    plan = base.copy()
    g = None
    ori = None
    for i in range(64):
        if i == 0 or 6 <= i <= 54 and i % 2 == 0:
            g = anchor(
                h,
                local[max(i, refid)],
                g,
                goals,
                steps=36 if i == 0 else 9,
                orient=ori,
                reg=1 if i == 0 else 8,
            )
            pts = h.fk(g)
            if i == 0:
                ori = (pts[TIPS] - pts[TIPS - 1])[:3]
            dp = pressure(
                h, g, np.array([[0, 0, -1], [0, 0, 0.55], [0, 0, 0.45]]) * force
            )

        plan[i, 1] = transform(g, p[i], r[i])
        plan[i, 1, 7:] = np.clip(
            g[7:] + dp * min(1, i / 3) * np.interp(i, [56, 59], [1, -0.5]), *h.limits
        )
    plan[:64, 1] = smooth(plan[:64, 1])
    plan[0, 1, 7:] = np.clip(plan[0, 1, 7:], *h.limits)
    for i in range(57, 64):
        plan[i, 1] = blend(plan[i, 1], base[i, 1], np.interp(i, [57, 62], [0, 1]))
    return plan


def transfer(
    base,
    plan,
    l,
    h,
    p,
    r,
    ll,
    lworld,
    idx,
    goals,
    force=10,
    close=54,
    release=56,
    gap=1.0,
    verbose=False,
    shift0=0.0,
    shift1=0.0,
    tilt=0.0,
    out=0.012,
):
    ref = ll[idx].mean(0)
    g = anchor(l, ref, None, np.array(goals) * 0.001, steps=48)
    loads = (
        np.array([[0, -1, 0], [0, 0.36, 0], [0, 0.31, 0], [0, 0.33, 0], [0, 0, 0]])
        * force
    )
    dp = pressure(l, g, loads)
    for i in range(36, 376):
        s = np.interp(i, [48, close - 3, close, close + 2], [-0.3, -0.3, 0, 1])
        x = transform(g, p[i], r[i])
        x[7:] = np.clip(x[7:] + s * dp, *l.limits)
        if i < close:
            shift = lworld[i, TIPS].mean(0) - r[i].apply(l.fk(g)[TIPS].mean(0)) - p[i]
            x[:3] += shift * np.interp(i, [48, close - 1], [1.0, 0.0])
            x[:3] += r[i].apply([0, 0, 0.006]) * np.interp(i, [48, close - 1], [1, 0])
        x[:3] += r[i].apply([shift0, shift1, tilt])
        plan[i, 0] = blend(base[i, 0], x, np.interp(i, [41, 48], [0, 1]))
    plan[36:372, 0] = smooth(plan[36:372, 0])
    old = plan.copy()
    for i in range(52, 66):
        a = np.interp(i, [release - 2, release + 1], [0, 1])
        g0 = old[min(i, 55), 1]
        k = min(i, 55)
        x = transform(g0, p[i] - (r[i] * r[k].inv()).apply(p[k]), r[i] * r[k].inv())
        x[7:] = np.clip(
            x[7:]
            - gap
            * a
            * pressure(
                h,
                transform(x, -r[i].inv().apply(p[i]), r[i].inv()),
                np.array([[0, 0, -1], [0, 0, 0.55], [0, 0, 0.45]]) * 11,
            ),
            *h.limits,
        )
        x[:3] += r[i].apply([out, -0.006, 0]) * np.interp(
            i, [release, release + 3], [0, 1]
        )
        plan[i, 1] = blend(
            x, base[i, 1], np.interp(i, [release + 1, release + 6], [0, 1])
        )
    plan[51:67, 1] = smooth(plan[51:67, 1])
    return plan


def generate(task):
    m = mj.MjModel.from_xml_path(str(task.scene_xml))
    l, h = Hand(m, "left"), Hand(m, "right")
    p, r, _, local = reference(task, "right")
    _, _, lworld, ll = reference(task, "left")
    base = build(task)
    goals = np.array([[137, 12, 26], [111, 12, -7], [159, 11, -6]]) * 0.001
    plan = pickup(base, h, p, r, local, goals, 5)
    plan = transfer(
        base,
        plan,
        l,
        h,
        p,
        r,
        ll,
        lworld,
        idx=[54, 57, 90],
        goals=[
            [48.1, 35.1, 3.8],
            [18.6, 4.3, 6.4],
            [47.8, 3.4, 5.6],
            [72.9, 1.2, -3.9],
            [92.4, -4.6, -1.0],
        ],
        force=13.33,
        close=55,
        release=55,
        gap=1.56,
        shift0=-0.0023,
        shift1=0.0071,
        tilt=-0.0056,
        out=-0.0059,
    )

    for hand, j, ref, idx, ratio in [
        (
            l,
            0,
            lworld,
            [37, 42, 47, 49, 52, 54, 60, 65],
            [0, 0.95, 0.88, 0.55, 0.28, 0.05, 0, 0],
        ),
        (
            h,
            1,
            reference(task, "right")[2],
            [57, 62, 65, 70, 75],
            [0, 0.2, 0.85, 0.65, 0],
        ),
    ]:
        for i in range(idx[0], idx[-1]):
            x = plan[i, j]
            u = np.interp(i, idx, ratio)
            y = hand.solve(ref[i], x, steps=10, tips=2.6, weight=5)
            plan[i, j] = blend(x, y, u)
        plan[idx[0] : idx[-1], j] = smooth(plan[idx[0] : idx[-1], j])
    for i in range(65, 376):
        keys = [65, 84, 146, 162, 185, 305, 320, 343, 361, 375]
        values = [
            [0, 0, 0],
            [0.06, 0, 0.04],
            [0.10, 0, 0.04],
            [0, 0.04, 0.02],
            [-0.15, 0.105, 0.035],
            [-0.15, 0.105, 0.035],
            [-0.04, 0.09, 0.03],
            [-0.1, 0.07, 0.01],
            [-0.2, -0.07, -0.06],
            [-0.2, -0.07, -0.06],
        ]
        change = [np.interp(i, keys, column) for column in zip(*values)]
        a = r[i] * Rotation.from_rotvec(change) * r[i].inv()
        pivot = p[i] + r[i].apply([0.05, 0.016, 0.005])
        plan[i, 0] = transform(plan[i, 0], pivot - a.apply(pivot), a)
        plan[i, 0, :3] += r[i].apply([0.004, 0, 0]) * np.interp(
            i, [64, 84, 310, 340], [0, 1, 1, 0]
        )
    for i in range(352, 376):
        plan[i, 0] = blend(
            plan[i, 0],
            base[i, 0],
            np.interp(i, [355, 365, 370, 375], [0, 0.32, 0.76, 1]),
        )
    plan[349:380, 0] = smooth(plan[349:380, 0])
    right_world = reference(task, "right")[2]
    for i in range(345, 410):
        x = plan[i, 1]
        y = h.solve(right_world[i], x, steps=10, tips=2.5, weight=5)
        plan[i, 1] = blend(
            x,
            y,
            np.interp(
                i,
                [345, 354, 362, 378, 391, 400, 410],
                [0, 0.85, 0.5, 0.18, 0.18, 0.7, 0],
            ),
        )
    plan[343:411, 1] = smooth(plan[343:411, 1])
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    np.save(Path(__file__).with_name("plan.npy"), generate(task))
    p, r, _, _ = reference(task, "left")
    np.save(
        Path(__file__).with_name("handle.npy"),
        np.c_[p + r.apply([0.05, 0.016, 0.005]), r.as_quat(scalar_first=True)],
    )
