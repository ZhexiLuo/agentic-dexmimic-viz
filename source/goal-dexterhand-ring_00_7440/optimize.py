import argparse
from pathlib import Path

import cma
import h2r_io
import mujoco as mj
import numpy as np
from motion import IDS, ORDER, B, C, G, J, N, Plan, approach, cycle, palm, quat, unit
from mujoco.rollout import Rollout
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as R


def initial_pose(task, m):
    a = mj.MjData(m)
    h = task.demo.hands["left"].joints_m[:, ORDER]
    p, q = task.demo.part_pose("ring")
    O = R.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
    x = unit(h[:, 17] - h[:, 5])
    z = unit(np.cross(x, h[:, 9] - h[:, 0]))
    H = np.stack([x, np.cross(z, x), z], -1)
    U = H.transpose(0, 2, 1) @ O
    w = R.from_matrix(H[0]) * R.from_rotvec(
        unit(np.cross(N, U[0, :, 1])) * np.arccos(N @ U[0, :, 1])
    )
    v0 = np.r_[
        p[0] * 10 - w.apply(C) * 0.01, (R.from_matrix(H[0]).inv() * w).as_rotvec(), G
    ]
    v0[[15, 19, 24]] = [0.9, 0.94, 0.72]
    a.qpos[36:39] = [0.6, 0.4, 1]

    def fun(v):
        W = R.from_matrix(H[0]) * R.from_rotvec(v[3:6])
        a.qpos[7:10] = v[:3] / 10
        a.qpos[10:14] = quat(W * R.from_matrix(J.T))
        a.qpos[14:36] = v[6:]
        mj.mj_fwdPosition(m, a)
        e = np.linalg.norm(a.xpos[IDS] - h[0], axis=1) * 1000
        c = W.inv().apply(p[0] - v[:3] / 10) * 1000
        n = W.inv().apply(O[0, :, 1])
        pen = np.zeros(m.ngeom)
        for g in a.contact:
            pen[g.geom2] = max(pen[g.geom2], -1000 * g.dist)
        reg = (
            np.sum(((v[6:] - v0[6:]) * 17) ** 2)
            + 2 * np.sum((c - C) ** 2)
            + np.sum(((n - N) * 82) ** 2)
        )
        cost = (
            max(0, e[4::4].mean() - 18) ** 2 * 9
            + 0.09 * e.mean() ** 2
            + reg
            + np.sum(np.maximum(pen - 0.55, 0) ** 2) * 55
        )
        cost += 80 * ((pen[38] - 0.7) ** 2 + (pen[46] - 0.5) ** 2)
        return cost

    bounds = [(-3, 12)] * 3 + [(-0.8, 0.8)] * 3 + list(m.jnt_range[2:24])

    res = minimize(
        fun,
        v0,
        bounds=bounds,
        method="L-BFGS-B",
        options={"maxiter": 140, "ftol": 1e-8},
    )
    fun(res.x)
    return a.qpos[7:36].copy()


def relative(q):
    r = R.from_quat(q[:, [11, 12, 13, 10]]).inv()
    c = r.apply(q[:, :3] - q[:, 7:10]) @ J * 1000
    u = R.from_matrix(J.T) * r * R.from_quat(q[:, [4, 5, 6, 3]])
    return c, u


def score(q):
    b, l, _ = q.shape
    center, u = relative(q.reshape(-1, q.shape[-1]))
    pos = np.linalg.norm(center - C, axis=1).reshape(b, l)
    tilt = np.linalg.norm(u.apply([0, 1, 0]) - N, axis=1).reshape(b, l) * 57
    spin = (u[:-1].inv() * u[1:]).as_rotvec(degrees=True)[:, 1]
    spin = np.r_[0, spin].reshape(b, l)[:, 1:].cumsum(1)
    return pos, tilt, spin


def state(m, a):
    init = np.empty(mj.mj_stateSize(m, mj.mjtState.mjSTATE_FULLPHYSICS))
    mj.mj_getState(m, a, init, mj.mjtState.mjSTATE_FULLPHYSICS)
    return init


def closure(m, start):
    a = mj.MjData(m)
    data = [mj.MjData(m) for _ in range(6)]
    start = start.copy()
    start[7:16] = G[:9]
    a.qpos[7:36] = start
    a.qpos[36:39] = [0.65, 0.4, 1.05]
    init = state(m, a)
    es = cma.CMAEvolutionStrategy(
        np.zeros(66), 0.6, {"seed": 21, "popsize": 18, "verbose": -9}
    )
    best = 1e8
    with Rollout(nthread=6) as pool:
        for g in range(65):
            X = es.ask()
            knots = np.array([start[7:] * 0.6 + B * 0.4, B, B]) + np.array(X).reshape(
                -1, 3, 22
            ) * np.tile(
                [
                    0.12,
                    0.09,
                    0.15,
                    0.1,
                    0.15,
                    0.1,
                    0.09,
                    0.2,
                    0.14,
                    0.15,
                    0.09,
                    0.2,
                    0.16,
                    0.15,
                    0.08,
                    0.2,
                    0.15,
                    0.03,
                    0.15,
                    0.1,
                    0.2,
                    0.12,
                ],
                (3, 1),
            )
            nt = 180
            u = np.zeros((len(X), nt, 44))
            u[:, :, :22] = np.repeat(knots, [45, 60, 75], axis=1)
            u[:, :, :22] = u[:, :, :22].clip(*m.actuator_ctrlrange[:22].T)
            q = pool.rollout(m, data, init, u, chunk_size=1)[0][:, ::6, 1:66]
            pos, tilt, spin = score(q)
            reg = np.linalg.norm((q[:, -1, 14:36] - G), axis=1)
            loss = (
                (pos + 0.65 * tilt).mean(1)
                + 0.45 * (pos + 0.7 * tilt).max(1)
                + 0.55 * np.abs(spin).mean(1)
                + 5 * reg
                + np.linalg.norm(X, axis=1) * 0.14
            )
            es.tell(X, loss)
            k = loss.argmin()
            if loss[k] < best:
                best = loss[k]
                selected = knots[k].clip(*m.actuator_ctrlrange[:22].T)
    return selected


def settle(task, m, start, prep):
    plan = Plan(task, {"start": start, "prep": prep, "cycle": np.zeros(66), "close": G})
    plan.reference(*approach(plan.start[7:]))
    a = mj.MjData(m)
    a.qpos[7:36] = plan.start
    a.qpos[36:39] = [0.6, 0.4, 1.0]
    mj.mj_forward(m, a)
    history = []
    z = plan.start
    rng = np.random.default_rng(1)
    for k in range(850):
        if k % 3 == 0:
            i = round(k / 10) + 1
            x, w = plan.feedforward(i)
            u = prep[np.searchsorted([45, 105], k, side="right")]
            history.append((k + rng.integers(2) * 5, np.r_[x, quat(w), u]))
        for arrive, u in reversed(history[-3:]):
            if arrive <= k:
                z = u
                break
        a.ctrl[:22] = z[7:]
        a.qfrc_applied[6:9] = 300 * (z[:3] - a.qpos[7:10]) - 62.43 * a.qvel[6:9]
        mj.mju_subQuat(a.qfrc_applied[9:12], z[3:7], a.qpos[10:14])
        a.qfrc_applied[9:12] *= 20
        a.qfrc_applied[9:12] -= 4.071 * a.qvel[9:12]
        mj.mj_step(m, a)
    rest = mj.MjData(m)
    rest.qpos[:] = a.qpos
    return state(m, rest)


def drive(m, init, base):
    data = [mj.MjData(m) for _ in range(7)]
    es = cma.CMAEvolutionStrategy(
        np.zeros(66), 0.68, {"seed": 52, "popsize": 22, "verbose": -9}
    )
    period = 90
    rng = np.random.default_rng(1000)
    with Rollout(nthread=len(data)) as pool:
        for g in range(31):
            X = es.ask()
            cycles = 3
            nt = period * cycles
            delay = rng.choice([0, 5], nt // 3)
            idx = np.arange(nt) // 3 * 3
            for k in range(0, nt, 3):
                if delay[k // 3] and k:
                    idx[k : k + 3] = idx[k - 1]
                    if k >= 6 and delay[k // 3 - 1]:
                        idx[k + 2] = k - 3
            ctrl = cycle(np.array(X), base, m.actuator_ctrlrange[:22], nt)[:, idx]
            u = np.concatenate([ctrl, np.zeros_like(ctrl)], axis=2)
            q = pool.rollout(m, data, init, u, chunk_size=1)[0][:, 5::6, 1:66]
            pos, tilt, spin = score(q)
            s = spin[:, 13::15]
            ds = np.diff(np.c_[np.zeros(len(X)), s], axis=1)
            reg = np.linalg.norm(q[:, :, 14:36] - G, axis=-1).mean(1)
            loss = (
                np.abs(ds - 14).mean(1)
                + np.maximum(0, pos - 5).mean(1) * 1.05
                + np.maximum(0, tilt - 7).mean(1) * 0.53
                + np.linalg.norm(X, axis=1) * 0.23
                + reg * 2.1
            )
            es.tell(X, loss)
    return es.mean


def sample_grips(plan):
    m = plan.hand.model
    a = mj.MjData(m)
    a.qpos[7:36] = plan.start
    a.qpos[36:39] = [0.6, 0.4, 1.0]
    mj.mj_forward(m, a)
    history = []
    z = plan.start
    rng = np.random.default_rng(1)
    bank = []
    for k in range(3529):
        if k >= 2600 and k % 36 == 0:
            bank.append(a.qpos.copy())
        if k % 3 == 0:
            f = {
                "tick": k,
                "episode_id": "local",
                "robot_q": a.qpos[7:].copy(),
                "bodies": {"object_ring": a.qpos[:7].copy()},
            }
            history.append((k + rng.integers(2) * 5, plan.control(f)))
        for arrive, u in reversed(history[-3:]):
            if arrive <= k:
                z = u
                break
        a.ctrl[:22] = z[7:]
        a.qfrc_applied[6:9] = 300 * (z[:3] - a.qpos[7:10]) - 62.43 * a.qvel[6:9]
        mj.mju_subQuat(a.qfrc_applied[9:12], z[3:7], a.qpos[10:14])
        a.qfrc_applied[9:12] *= 20
        a.qfrc_applied[9:12] -= 4.071 * a.qvel[9:12]
        mj.mj_step(m, a)
    return np.array(bank)


def reset(m, q, w, c, u):
    a = mj.MjData(m)
    a.qpos[:] = q
    a.qpos[7:10] = [0, -0.2, 1.24]
    a.qpos[10:14] = quat(w * R.from_matrix(J.T))
    a.qpos[:3] = a.qpos[7:10] + w.apply(c * 0.001)
    a.qpos[3:7] = quat(w * u)
    return state(m, a)


def loss(q, hand, desired):
    b, l, _ = q.shape
    c, r = relative(q.reshape(-1, 65))
    n = r.apply([0, 1, 0])
    spin = (r[0::l].inv() * r[l - 1 :: l]).as_rotvec(degrees=True)[:, 1]
    pos = np.linalg.norm(c - [-23, 99, 73], axis=1).reshape(b, l)
    tilt = np.linalg.norm(n - [-0.76, -0.60, 0.24], axis=1).reshape(b, l) * 57
    tips = np.stack([hand.points(f)[4::4] for f in q[:, -1, 14:36]]) * 1000
    d = tips - desired
    shape = np.linalg.norm(d - d.mean(1, keepdims=True), axis=2).mean(1)
    return (
        shape
        + 0.26 * pos[:, -1]
        + 0.28 * tilt[:, -1]
        + 0.35 * np.abs(spin - 4)
        + np.maximum(0, pos.max(1) - 27)
    )


def final_grip(plan):
    m = plan.hand.model
    h = plan.h
    H = palm(h)
    desired = (
        np.mean((h[410:, 4::4] - h[410:, :1]) @ H[410:].as_matrix(), axis=0) * 1000
    )
    bank = sample_grips(plan)
    c, r = relative(bank)

    initials = np.array([reset(m, q, H[420], cc, rr) for q, cc, rr in zip(bank, c, r)])
    data = [mj.MjData(m) for _ in range(6)]
    rng = np.random.default_rng(55)
    nominal = 0.5 * (plan.hold + plan.finish)
    scale = np.array(
        [
            0.15,
            0.12,
            0.17,
            0.11,
            0.16,
            0.14,
            0.10,
            0.2,
            0.16,
            0.15,
            0.1,
            0.23,
            0.22,
            0.17,
            0.13,
            0.2,
            0.17,
            0.065,
            0.2,
            0.15,
            0.22,
            0.18,
        ]
    )
    es = cma.CMAEvolutionStrategy(
        np.zeros(22), 0.82, {"seed": 84, "popsize": 15, "verbose": -9}
    )
    with Rollout(nthread=6) as pool:
        for g in range(65):
            X = es.ask()
            ids = rng.choice(len(bank), 3, replace=False)
            u = (nominal + np.array(X) * scale).clip(*m.actuator_ctrlrange[:22].T)
            ctrl = np.zeros((len(X), 3, 210, 44))
            f0 = bank[ids, 14:36]
            ctrl[:, :, :, :22] = (
                f0[None, :, None, :]
                + (u[:, None, None, :] - f0[None, :, None, :])
                * np.minimum(1, np.arange(210) / 85)[None, None, :, None]
            )
            init = np.tile(initials[ids], (len(X), 1))
            q = pool.rollout(m, data, init, ctrl.reshape(-1, 210, 44), chunk_size=1)[0][
                :, ::12, 1:66
            ]
            cost = loss(q, plan.hand, desired).reshape(-1, 3)
            value = cost.mean(1) + 0.6 * cost.std(1) + np.linalg.norm(X, axis=1) * 0.35
            es.tell(X, value)
            if g % 10 == 0:
                print(g, value.min(), value.mean())
    return (nominal + es.mean * scale).clip(*m.actuator_ctrlrange[:22].T)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    m = mj.MjModel.from_xml_path(str(task.scene_xml))
    start = initial_pose(task, m)
    print("Approach", start)
    prep = closure(m, start)
    print("Closure", prep)
    init = settle(task, m, start, prep)
    print("Settled pose", init[1:37])
    params = drive(m, init, prep[-1])
    parameters = {"start": start, "prep": prep, "cycle": params, "close": G}
    parameters["close"] = final_grip(Plan(task, parameters))
    np.savez(args.output, **parameters)


if __name__ == "__main__":
    main()
