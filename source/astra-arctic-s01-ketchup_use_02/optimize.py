import argparse

import h2r_io
import mujoco as mj
import numpy as np
from handover import adjust, prepare
from main import Controller
from plan import MANO, ROOT, fit_hand, quat, rot, smooth, targets


def simulate(q, u, end=110, delay=5, cache=None):
    d = mj.MjData(m)
    d.qpos[:8] = np.r_[p[0], quat(r[0]), 2.397427]
    d.qpos[8:] = q[0].ravel()
    policy = Controller(q, u)
    x = []
    z = []
    a = []
    if cache:
        d = mj.MjData(m)
        d.qpos[:], d.qvel[:], d.qacc_warmstart[:] = cache[0]
        x, z, a = [v.copy() for v in cache[1:]]
    for k in range(len(x), end * 10 + 1):
        if k == 810 and not cache:
            cache.extend(
                [(d.qpos.copy(), d.qvel.copy(), d.qacc_warmstart.copy()), x.copy(), z.copy(), a.copy()]
            )
        x.append(d.qpos[8:].copy())
        z.append(d.qpos[:8].copy())
        i = max(0, k - delay)
        a.append(policy.step({"tick": k, "robot_q": x[i], "bodies": {"object_bottom": z[i][:7]}}))
        cmd = a[max(0, k - 2)]
        hand = d.qpos[8:].reshape(2, 29)
        v = d.qvel[7:].reshape(2, 28)
        tau = d.qfrc_applied[7:].reshape(2, 28)
        tau[:, :3] = 300 * (cmd[:, :3] - hand[:, :3]) - 62.4 * v[:, :3]
        tau[:, 3:6] = 20 * (rot(hand[:, 3:7]).inv() * rot(cmd[:, 3:7])).as_rotvec() - 4.07 * v[:, 3:6]
        d.ctrl[:] = cmd[:, 7:].ravel()
        mj.mj_step(m, d)
    return np.array(x)[::10].reshape(-1, 2, 29), np.array(z)[::10]


def loss(x, end):
    path = adjust(base.copy(), x, r)
    u = targets(m, path[790 : end * 10 + 4])
    cmd = np.zeros_like(path)
    cmd[790 : 790 + len(u)] = u
    xx, z = simulate(path, cmd, end, cache=cache)
    rr = rot(z[90:, 3:7])
    err = np.linalg.norm(rr.apply(c) + z[90:, :3] - ref[90 : end + 1], axis=-1) * 1000
    da = (rr * r[90 : end + 1].inv()).magnitude() * 57.3
    tips = []
    for k in range(90, end + 1, 2):
        d.qpos[8:] = xx[k].ravel()
        mj.mj_kinematics(m, d)
        tips.extend(np.linalg.norm(d.xpos[ids[:, 4::4]] - h[k, :, 4::4], axis=2).mean(1) * 1e3)
    obj = err + 1.6 * da
    return (
        obj.mean()
        + obj[-5:].mean() * 0.75
        + np.maximum(np.array(tips) - 24, 0).mean() * 2
        + np.max(tips) * 0.5
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task")
    task = h2r_io.load_task(parser.parse_args().task)
    m = mj.MjModel.from_xml_path(str(task.scene_xml))
    q = smooth(
        np.stack(
            [
                fit_hand(m, i, task.demo.hands[s].joints_m[:, MANO])
                for i, s in enumerate(task.hand_sides)
            ],
            axis=1,
        )
    )
    (m, d, p, r, h, ids, q), base = prepare(m, task.demo, q)
    c = m.body_ipos[1]
    ref = p + r.apply(c)
    cache = []
    simulate(base, targets(m, base), 82, cache=cache)
    rng = np.random.default_rng(12)
    mean = np.array(
        [
            0,
            -11,
            18,
            0,
            -4,
            -4,
            -0.12,
            0.2,
            -0.08,
            0.12,
            -0.25,
            -0.1,
            -0.16,
            0,
            0,
            0,
            0.15,
            -0.15,
            0.15,
            0,
            0.2,
            -0.1,
            -0.1,
        ]
    )
    std = np.array(
        [
            9,
            9,
            10,
            7,
            9,
            8,
            0.2,
            0.14,
            0.18,
            0.19,
            0.28,
            0.14,
            0.2,
            8,
            10,
            10,
            0.15,
            0.13,
            0.15,
            0.1,
            0.14,
            0.12,
            0.16,
        ]
    )
    elite = []
    for j in range(13):
        pop = rng.normal(mean, std, (14, len(std)))
        pop[0] = mean
        if j:
            pop[1] = elite[0]
        scores = np.array([loss(x, 119 if j < 4 else 142) for x in pop])
        elite = pop[scores.argsort()[:4]]
        mean = elite.mean(0)
        std = 0.55 * std + 0.45 * elite.std(0)
        print(j, round(scores.min(), 2), round(scores.mean(), 2), elite[0].round(3))
        np.save(ROOT / "handover.npy", elite[0])
