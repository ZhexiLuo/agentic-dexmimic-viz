import mujoco as mj
import numpy as np
from kinematics import TIPS, Hand, Rotation, quat, rotation, transform
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d


def grasp(h, start, end, centers, normal, force):
    pads = np.array(centers) * 0.001
    src = h.local[start:end].mean(0)
    if start == 12:
        src[[16, 20], 1] = 0.014
        src[[15, 19], 1] = 0.028
        src[0, 1] = 0.098
    q = h.fit(src, pads=pads, iterations=45)
    pos = h.fk(q)
    k = TIPS[: len(pads)]
    forces = (
        np.array([-1] + [1 / (len(k) - 1)] * (len(k) - 1))[:, None]
        * np.array(normal)
        * force
    )
    torque = sum(h.jacobian(c, h.ids[j]).T @ f for c, j, f in zip(pads, k, forces))
    opening = np.zeros(22)
    for j, load in zip(k, forces):
        jac = h.jacobian(pos[j], h.ids[j])[:, 6:]
        direction = load / np.linalg.norm(load)
        opening -= jac.T @ np.linalg.solve(
            jac @ jac.T + np.eye(3) * 0.00035, direction * 0.019
        )
    return q, torque[6:], opening


def free_motion(h):
    raw = []
    prev = None
    for x in h.human:
        prev = h.fit(x, prev, iterations=7 if raw else 30)
        raw.append(prev)
    return np.array(raw)


def schedules(h, stage):
    if h.side == "right":
        grasps = [
            (
                0,
                47,
                12,
                40,
                [[33, 11, -22], [-51, 11, -10], [-51, 11, -35]],
                [1, 0, 0],
                10,
            ),
            (
                56,
                77,
                57,
                72,
                [[-8, -10, -23], [-18, 28, -19], [5, 28, -30]],
                [0, -1, 0],
                8,
            ),
            (
                88,
                118,
                89,
                110,
                [[0, -10, 27], [-14, 28, 27], [12, 28, 31]],
                [0, -1, 0],
                8,
            ),
            (
                137,
                191,
                146,
                170,
                [[0, 31, -21], [-13, -7, -23], [13, -7, -23]],
                [0, 1, 0],
                8,
            ),
            (
                204,
                228,
                209,
                224,
                [[-10, -10, 29], [-24, 28, 26], [4, 28, 27]],
                [0, -1, 0],
                8,
            ),
        ]
    else:
        grasps = [
            (43, 58, 43, 51, [[-7, 31, 28], [-19, -7, 28], [5, -7, 27]], [0, 1, 0], 11),
            (
                76,
                92,
                78,
                90,
                [[-26, -10, 10], [-27, 28, 24], [-28, 28, -4]],
                [0, -1, 0],
                7,
            ),
            (
                116,
                146,
                125,
                144,
                [[32, 11, 7], [-52, 4, -6], [-52, 4, 18]],
                [1, 0, 0],
                11,
            ),
            (
                188,
                207,
                190,
                207,
                [[32, 10, 12], [-52, 7, 25], [-52, 7, 2]],
                [1, 0, 0],
                11,
            ),
            (
                225,
                265,
                231,
                258,
                [[32, 10, 0], [-52, 10, -12], [-52, 10, 13]],
                [1, 0, 0],
                9,
            ),
        ]
        if stage >= 2:
            grasps[3] = (
                188,
                207,
                190,
                207,
                [[32, 10, 11], [-52, 7, 24], [-52, 7, 0]],
                [1, 0, 0],
                11,
            )
        if stage == 0:
            grasps[2] = (
                116,
                146,
                125,
                144,
                [[32, 10, 9], [-52, 10, -4], [-52, 10, 20]],
                [1, 0, 0],
                9,
            )
    return grasps


def frames(h, stage, raw):
    q = raw.copy()
    tau = np.zeros((len(q), 22))
    t = np.arange(len(q))
    for a, b, i, j, pads, n, f in schedules(h, stage):
        pose, effort, opening = grasp(h, i, j, pads, n, f)
        poses = np.tile(pose, (len(q), 1))
        dist = np.maximum(a - t, t - b)
        if a == 137 and stage > 0:
            alt, extra, op = grasp(
                h, 178, 191, [[-4, 31, -23], [-23, -7, -28], [9, -7, -21]], n, f
            )
            w = np.clip((t - 168) / 11, 0, 1)[:, None]
            poses += w * (alt - pose)
            delta = (rotation(alt[3:7]) * rotation(pose[3:7]).inv()).as_rotvec()
            poses[:, 3:7] = quat(Rotation.from_rotvec(w * delta) * rotation(pose[3:7]))
            opening = op
            effort = effort + w * (extra - effort)
        if a == 137 and stage >= 2:
            u = np.interp(t, [179, 185, 192, 196], [0, 1, 1, 0])[:, None]
            turn = Rotation.from_rotvec(u * [-0.09, 0.29, 0.07])
            poses[:, :3] = turn.apply(poses[:, :3]) + u * [0.024, -0.006, 0.002]
            poses[:, 3:7] = quat(turn * rotation(poses[:, 3:7]))
        if a == 188 and stage >= 2:
            adjust = np.interp(t, [180, 185, 188, 196], [0, 1, 1, 0])[:, None]
            rot = Rotation.from_rotvec(adjust * np.array([0.05, -0.15, -0.06]))
            poses[:, :3] = rot.apply(poses[:, :3]) + adjust * [-0.022, -0.003, -0.021]
            poses[:, 3:7] = quat(rot * rotation(poses[:, 3:7]))
        if a == 0:
            poses[:8, 1] += np.linspace(0.006, 0, 8)
            poses[:8, 2] -= np.linspace(0.009, 0, 8)
            poses[:, 1] += np.interp(t, [0, 7, 17, 37], [0, 0.003, 0.011, 0.01])
            poses[:, 0] -= np.interp(t, [0, 9, 20], [0, 0, 0.005])
        else:
            poses[:a, :3] += (
                np.clip((a - t[:a] - 1) / 4, 0, 1)[:, None] * pose[:3] * 0.20
            )
        poses[b + 1 :, :3] += (
            np.clip((t[b + 1 :] - b - 1) / 3, 0, 1)[:, None] * pose[:3] * 0.19
        )
        poses[:, 7:] = np.clip(
            poses[:, 7:] + opening * np.clip(dist[:, None] / 2, 0, 1), *h.limits
        )
        goal = transform(poses, h.p, h.r)
        w = np.clip(1 - (dist - 1) / 4, 0, 1)[:, None]
        diff = rotation(goal[:, 3:7]) * rotation(q[:, 3:7]).inv()
        rot = Rotation.from_rotvec(diff.as_rotvec() * w) * rotation(q[:, 3:7])
        q += w * (goal - q)
        q[:, 3:7] = quat(rot)
        for l in np.where((dist >= 1) & (dist <= 4))[0]:
            x = h.fk(q[l])
            offset = (h.human[l, TIPS] - x[TIPS]).mean(0)
            q[l, :3] += (
                offset
                * min(1, (dist[l] - 0.4) / 2)
                * (0.30 if a == 188 and stage >= 2 else 1.0)
            )
        tau += np.clip((1 - dist[:, None]) / 2, 0, 1) * effort
    for i, x in enumerate(q):
        pos = h.fk(x)
        delta = h.human[i] - pos
        keyerr = np.linalg.norm(delta, axis=-1).mean()
        tiperr = np.linalg.norm(delta[TIPS], axis=-1).mean()
        if stage >= 2 and h.side == "left" and 183 <= i <= 191:
            for j in (16, 20):
                jac = h.jacobian(pos[j], h.ids[j])[:, 19:]
                x[20:] += jac.T @ np.linalg.solve(
                    jac @ jac.T + np.eye(3) * 0.0007, delta[j] * 0.65
                )
            x[7:] = np.clip(x[7:], *h.limits)
            continue
        if keyerr > 0.032 or tiperr > 0.024:
            adjust = 0.4 * delta.mean(0) + 0.6 * delta[TIPS].mean(0)
            x[:3] += (
                min(1, max(keyerr - 0.032, tiperr - 0.024) / 0.012) * adjust
                if i > 4
                else 0.0
            )
    return q, tau


def plan_hand(h, stage, raw):
    q, tau = frames(h, stage, raw)
    q[:, 3:7] *= np.cumprod(
        np.r_[1, np.sign(np.sum(q[1:, 3:7] * q[:-1, 3:7], axis=1))]
    )[:, None]
    raw = np.c_[q, tau]
    smooth = gaussian_filter1d(raw, 1.25, axis=0, mode="nearest")
    ticks = np.arange((len(q) - 1) * 10 + 1)
    traj = CubicSpline(np.arange(len(q)) * 10, smooth)(ticks)
    wrist = traj[:, :3]
    r = rotation(traj[:, 3:7])
    x = traj[:, 7:29]
    v = np.gradient(wrist, axis=0) * 300
    omega = (r[1:] * r[:-1].inv()).as_rotvec() * 300
    omega = np.vstack((omega, omega[-1]))
    ang = 0.204 * omega + 0.0104 * np.gradient(omega, axis=0) * 300
    angle = np.linalg.norm(ang, axis=-1, keepdims=True)
    cmdr = Rotation.from_rotvec(ang / np.maximum(1, angle / 3.05)) * r
    cmdp = wrist + 0.208 * v + 0.0109 * np.gradient(v, axis=0) * 300
    k = h.model.actuator_gainprm[:22, 0]
    b = -h.model.actuator_biasprm[:22, 2]
    cmdx = x + (traj[:, 29:] + b * np.gradient(x, axis=0) * 300) / k
    initial = np.r_[wrist[0], quat(r[0]), np.clip(x[0], *h.limits)]
    return (
        initial,
        np.c_[cmdp, quat(cmdr), np.clip(cmdx, *h.limits)],
        np.c_[wrist, quat(r), x],
    )


def plan(task, stages):
    model = mj.MjModel.from_xml_path(str(task.scene_xml))
    hands = [Hand(task, model, s) for s in task.hand_sides]
    free = [free_motion(h) for h in hands]
    plans = []
    for stage in range(stages):
        init, commands, _ = zip(*(plan_hand(h, stage, x) for h, x in zip(hands, free)))
        plans.append(np.hstack(commands))
    return np.concatenate(init), plans
