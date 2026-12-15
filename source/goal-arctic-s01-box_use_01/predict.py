import multiprocessing as mp
import h2r_io
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as R
from plan import points, reference

STEP = 6
HORIZON = 24
SAMPLES = 32


def init(path, q, a):
    global model, ref, ids, goal, axes, pose, drive, offsets
    task = h2r_io.load_task(path)
    model = mj.MjModel.from_xml_path(str(task.scene_xml))
    ref = reference(task)
    ids = points(model)
    pos, quat = task.demo.part_pose("bottom")
    r = R.from_quat(quat, scalar_first=True)
    axes = (r * r[0].inv() * R.from_euler("z", 0.015)).as_matrix()
    offsets = np.array(
        [[0, 0, 0], [0.13, 0.125, -0.08], [0.13, 0.125, 0.23], [0.19, 0.225, 0.07]]
    )
    goal = np.stack(
        [
            pos[:, None]
            + offsets
            @ R.from_quat(task.demo.part_pose(key)[1], scalar_first=True)
            .as_matrix()
            .transpose(0, 2, 1)
            for key in ("bottom", "top")
        ],
        1,
    )
    global shell, surfaces, angles, hinges
    shell = (
        np.array(
            [
                [x, y, z]
                for x in [-0.205, -0.074, 0.061]
                for y in [0.02, 0.126, 0.231]
                for z in [-0.071, -0.009]
            ]
        )
        @ axes[0].T
        @ r[0].as_matrix()
    )
    angles = np.stack([task.demo.part_pose(key)[1] for key in ("bottom", "top")], 1)
    hinges = task.demo.arrays["joint_hinge_rad"].ravel()
    surfaces = pos[:, None, None] + shell @ R.from_quat(
        angles.reshape(-1, 4), scalar_first=True
    ).as_matrix().reshape(-1, 2, 3, 3).transpose(0, 1, 3, 2)
    pose, drive = q, a


def shift(x, k, delta):
    for j, sign in enumerate([1, -1]):
        fx, fy, fz, bend = delta[j, :4]
        x[j, :3] += axes[k, :, 0] * (-sign * fx / 300) + axes[k, :, 1] * (fy / 300)
        x[j, 2] += fz / 300
        x[j, [12, 16, 20, 25]] += bend * 0.35
        x[j, [14, 18, 22, 27]] += bend
        x[j, 7] += bend * 0.7
        if delta.shape[1] > 4:
            mj.mju_quatIntegrate(x[j, 3:7], delta[j, 4:7], 0.05)
            x[j, 8] += delta[j, 7]
            x[j, [12, 16, 20, 25]] += delta[j, 8:12]
            x[j, [14, 18, 22, 27]] += 0.5 * delta[j, 8:12]
            x[j, 9] += delta[j, 12]
            x[j, 11] += delta[j, 13]
    x[:, 7:] = np.clip(x[:, 7:], *model.actuator_ctrlrange[:22].T)
    return x


def cost(data, i):
    mj.mj_kinematics(model, data)
    err = np.linalg.norm(data.xpos[ids] - ref[i], axis=-1)
    hand = max(err.mean(1).max() / 0.04, err[:, 4::4].mean(1).max() / 0.03)
    if i >= 576:
        obj = data.xpos[1:3, None] + shell @ data.xmat[1:3].reshape(2, 3, 3).transpose(
            0, 2, 1
        )
        distance = np.linalg.norm(obj - surfaces[i], axis=2).mean() / 0.05
        cosine = np.min(np.abs(np.sum(data.xquat[1:3] * angles[i], axis=1)))
        angle = (
            max(2 * np.arccos(min(cosine, 1)), abs(data.qpos[7] - hinges[i])) / 0.5236
        )
        peak = max(hand, distance, angle)
        if i >= 726:
            return (
                1.5 * distance
                + hand
                + 0.3 * angle
                + 9 * max(0, hand - 0.77)
                + 9 * max(0, distance - 0.77)
                + 7 * max(0, angle - 0.75)
                + 6 * max(0, peak - 0.92)
            )
        return (
            1.6 * distance
            + hand
            + 0.45 * angle
            + 10 * max(0, peak - 0.75)
            + 4 * max(0, peak - 0.9)
        )
    obj = data.xpos[1:3, None] + offsets @ data.xmat[1:3].reshape(2, 3, 3).transpose(
        0, 2, 1
    )
    objerr = np.linalg.norm(obj - goal[i], axis=2).mean() / 0.05
    return (
        1.35 * objerr + 0.5 * hand + 7 * max(0, hand - 0.74) + 5 * max(0, objerr - 0.78)
    )


def predict(args):
    from main import control

    start, q, v, adjustment = args
    d = mj.MjData(model)
    d.qpos[:] = q
    d.qvel[:] = v[: model.nv]
    history = []
    for dt in np.arange(-8, 0):
        old = q.copy()
        mj.mj_integratePos(model, old, v[: model.nv], dt / 300)
        history.append(old[8:])
    costs = []
    pending = v[model.nv :]
    for k in range(start * 10, (start + HORIZON) * 10):
        history.append(d.qpos[8:].copy())
        if k % 3 == 0:
            frame = dict(tick=k, robot_q=history[max(-9, -len(history))])
            target = control(frame, pose, drive)
            idx = (k - start * 10) // (10 * STEP)
            shift(target, k // 10, adjustment[idx])
            if pending.size:
                target, pending = pending.reshape(2, 29), target.ravel()
            d.ctrl[:] = target[:, 7:].ravel()
        for j in range(2):
            p = d.qpos[8 + j * 29 : 15 + j * 29]
            f = d.qfrc_applied[7 + j * 28 : 13 + j * 28]
            vel = d.qvel[7 + j * 28 : 13 + j * 28]
            f[:3] = (target[j, :3] - p[:3]) * 300 - 62.42 * vel[:3]
            mj.mju_subQuat(f[3:], target[j, 3:7], p[3:])
            f[3:] = f[3:] * 20 - 4.07 * vel[3:]
        mj.mj_step(model, d)
        if k % 10 == 9:
            costs.append(cost(d, (k + 1) // 10))
    return np.mean(costs) + 0.35 * max(costs) + 0.4 * np.mean(costs[-4:])


def state(frame):
    body = np.array(frame["bodies"]["object_bottom"])
    q = np.r_[body[:7], frame["object_q"], frame["robot_q"]]
    omega = R.from_quat(q[3:7], scalar_first=True).inv().apply(body[10:13])
    v = np.r_[body[7:10], omega, frame["object_dq"], frame["robot_dq"]]
    lag = np.full_like(v, 0.016)
    lag[:7] = 0.018
    lag[7:13] = lag[35:41] = 0.027
    mj.mj_integratePos(model, q, v * lag, 1.0)
    if frame["tick"] >= 5760:
        v = np.r_[v, frame["effective_target"]]
    return q, v


class Planner:
    def __init__(self, path, q, a):
        init(path, q, a)
        self.pool = mp.get_context("fork").Pool(20)
        self.changes = {}
        self.rng = np.random.default_rng(43)

    def update(self, frames):
        i = frames[0]["tick"] // 10
        if i >= 576:
            self.transfer(frames, i)
            return
        jobs = []
        options = {}
        for f in frames:
            key = f["episode_id"]
            x, v = state(f)
            old = self.changes.get(key, np.zeros((4, 2, 4)))
            center = np.concatenate([old[1:], np.zeros_like(old[:1])])
            size = 4.0
            cand = self.rng.normal(
                center * 0.80, [size, size, size, 0.24], (SAMPLES, 4, 2, 4)
            )
            cand[2:] += self.rng.normal(
                0, [size * 0.6, size * 0.6, size * 0.6, 0.12], (SAMPLES - 2, 1, 2, 4)
            )
            if 174 <= i <= 204 and (x[:3] - goal[i, 0, 0]) @ axes[i, :, 0] < -0.008:
                cand[2:, :, :, :3] += [[[-4, 1, 1], [6, 1, 3]]]
                cand[2:, :, 1, 3] += 0.15
            cand[0] = 0
            cand[1] = center
            options[key] = cand
            jobs.extend((i, x, v, c) for c in cand)
        scores = np.array(self.pool.map(predict, jobs, chunksize=1)).reshape(
            len(frames), SAMPLES
        )
        for (key, cand), score in zip(options.items(), scores):
            idx = np.argsort(score)
            self.changes[key] = (
                cand[idx[0]]
                if score[idx[0]] < 0.8 * score[idx[2]]
                else np.average(cand[idx[:3]], axis=0, weights=[0.6, 0.25, 0.15])
            )

    def transfer(self, frames, i):
        keys = [f["episode_id"] for f in frames]
        states = [state(f) for f in frames]
        rng = np.random.default_rng(i + 56)
        center = np.stack([self.changes[k] for k in keys])
        shifted = np.concatenate([center[:, 1:], np.zeros_like(center[:, :1])], axis=1)
        center = (center + shifted) / 2 if 705 <= i <= 810 else shifted
        force = np.zeros_like(center[:, :, :, :4])
        for s in range(4):
            k = i + 6 * s
            if 602 <= k < 635:
                force[:, s] = [[6, 7, 1, 0.2], [9, 5, 0, 0.15]]
            if 635 <= k <= 770:
                force[:, s] = [[8, 9, 7, 0.26], [9, 7, 6, 0.10]]
            if 750 <= i < 756 and k <= 814:
                force[:, s] = [[-3, 3, 4, 0.12], [4, 7, 6, 0.22]]
        mu = 0.5 * (center[:, :, :, :4] + force)
        std = np.full_like(mu, 7.0)
        std[:, :, :, 3] = 0.30
        width = 4
        if i >= 600:
            width = 14
            if center.shape[-1] == 4:
                center = np.pad(center, ((0, 0), (0, 0), (0, 0), (0, 10)))
            force = np.pad(force, ((0, 0), (0, 0), (0, 0), (0, 10)))
            if i >= 756:
                force[:, :, 0, 0:4] = [-8, 1, 4, 0.35]
                force[:, :, 1, 0:4] = [7, 4, 5, 0.26]
            std = np.broadcast_to(
                [
                    11,
                    10,
                    10,
                    0.44,
                    1.4,
                    1.4,
                    1.4,
                    0.20,
                    0.22,
                    0.23,
                    0.23,
                    0.24,
                    0.36,
                    0.4,
                ],
                center.shape,
            ).copy()
            if i < 702:
                std *= 0.64
            elif i < 750:
                std *= 0.85
                force[:, :, 0, :4] = [4, 4, 6, 0.18]
                force[:, :, 1, :4] = [6, 3, 4, 0.16]
            elif i < 786:
                force[:, :, 1, :4] = [1, 2, -5, -0.05]
            mu = 0.7 * center + 0.3 * force
        winner = center
        for _ in range(5 if 600 <= i < 642 else 3):
            cand = rng.normal(mu[:, None], std[:, None], (len(keys), 32, 4, 2, width))
            for row, (x, _) in enumerate(states):
                _, dy, dz = (x[:3] - goal[i, 0, 0]) @ axes[i]
                if i == 600 and dz > 0.03:
                    cand[row, 4:, 0, :, :3] += [[2, -7, -6], [2, -7, -6]]
                if 606 <= i <= 624 and dz < -0.008:
                    cand[row, 4:, :, :, :3] += [[2, 4, 5], [3, 3, 3]]
                if 624 <= i <= 636 and dy < -0.016:
                    cand[row, 4:, :, 1, :4] += [4, 4, 4, 0.18]
            if 702 <= i <= 804:
                cand[:, 4:, 1:] = 0.7 * cand[:, 4:, 1:] + 0.3 * cand[:, 4:, :-1]
            cand[:, 0] = winner
            cand[:, 1] = mu
            cand[:, 2] = 0.0
            cand[:, 3] = force
            jobs = [(i, x, v, c) for (x, v), cs in zip(states, cand) for c in cs]
            scores = np.array(self.pool.map(predict, jobs, chunksize=1)).reshape(
                len(keys), 32
            )
            elite = np.stack([cs[np.argsort(sc)[:6]] for cs, sc in zip(cand, scores)])
            mu = elite.mean(1)
            std = 0.75 * elite.std(1) + 0.16 * std
            winner = elite[:, 0]
        if i >= 702:
            winner = 0.9 * winner + 0.1 * mu
        for key, win in zip(keys, winner):
            self.changes[key] = win

    def apply(self, frame, target):
        tick = frame["tick"]
        if 1740 <= tick < 8280:
            return shift(target, tick // 10, self.changes[frame["episode_id"]][0])
        return target
