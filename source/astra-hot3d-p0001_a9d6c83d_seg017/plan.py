import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from kinematics import DIGITS, TIPS, Hand, Rot, Scene, grasp, quat, rot
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d


def smooth(x: np.ndarray, width: float) -> np.ndarray:
    return gaussian_filter1d(x, width, axis=0, mode="nearest")


def continuous(q: np.ndarray) -> np.ndarray:
    sign = np.sign(np.sum(q[1:] * q[:-1], axis=1)).cumprod()
    return q * np.r_[1, sign][:, None]


def blend(t: np.ndarray, a: float, b: float) -> np.ndarray:
    x = np.clip((t - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def align(x: np.ndarray, y: np.ndarray, reg: float) -> tuple[Rot, np.ndarray]:
    w = np.ones(21)
    w[TIPS] = 5
    w /= w.sum()
    a, b = w @ x, w @ y
    cov = ((y - b) * w[:, None]).T @ (x - a) + reg * np.eye(3)
    u, _, v = np.linalg.svd(cov)
    u[:, -1] *= np.linalg.det(u @ v)
    r = Rot.from_matrix(u @ v)
    return r, b - r.apply(a)


def transform(q: np.ndarray, r: Rot, p: np.ndarray) -> np.ndarray:
    return np.r_[r.apply(q[:3]) + p, quat(r * rot(q[3:7])), q[7:]]


def free_motion(h: Hand, frames: range, start: np.ndarray, ref: np.ndarray) -> np.ndarray:
    q = start
    weights = np.ones(21)
    weights[TIPS] = 2
    path = []
    for i in frames:
        r, p = align(h.forward(q), ref[i], 0.00005)
        q = h.fit(transform(q, r, p), ref[i], weights, 7)
        path.append(q)
    return np.array(path)


def grip(h: Hand, q: np.ndarray, torques: np.ndarray, forces: np.ndarray) -> np.ndarray:
    h.forward(q)
    mj.mj_fwdPosition(h.m, h.d)
    tau = np.zeros(22)
    maps, matrices = [], []
    for digit, load in zip(DIGITS, [-14, 3.5, 4.5, 4, 2]):
        g = h.m.geom(f"{h.side}_{digit}_elastomer").id
        line = np.empty(6)
        near = min(h.obj, key=lambda i: mj.mj_geomDistance(h.m, h.d, g, i, 0.2, None))
        mj.mj_geomDistance(h.m, h.d, g, near, 0.2, line)
        j = h.jacobian(h.m.geom_bodyid[g], line[:3])
        tau += load * (1 if h.i else -1) * j[0, 6:]
        maps.append(j[:, 6:])
        matrices.append(np.vstack([np.eye(3), np.cross(line[3:] - h.scene.com, np.eye(3)).T]))
    a = np.hstack(matrices)
    b = np.vstack(maps)
    # Distribute the load over five pads, then map each contact force to joint torque.
    ext = np.c_[forces, torques] @ np.linalg.pinv(a).T @ b
    tau = 1.30 * tau + ext
    return tau / h.m.actuator_gainprm[h.ctrl, 0]


def carry_path(scene: Scene, holds: list) -> tuple[np.ndarray, Rot, np.ndarray, Rot]:
    t = np.arange(len(scene.p))
    offsets, turns = [], []
    for h, q in zip(scene.hands, holds):
        x = h.forward(q)
        fits = [align(x, y, 0.00068) for y in scene.local[h.i]]
        turns.append(np.array([r.as_rotvec() for r, _ in fits]))
        offsets.append(np.array([r.apply(scene.com) + p - scene.com for r, p in fits]))
    w = blend(t, 114, 121)[:, None]
    rv = smooth(turns[0] * (1 - w) + turns[1] * w, 2.2)
    rv *= np.minimum(1, 0.29 / np.linalg.norm(rv, axis=1, keepdims=True))
    dr = Rot.from_rotvec(rv * blend(t, 4, 17)[:, None])
    delta = smooth(offsets[0] * (1 - w) + offsets[1] * w, 2.2)
    delta *= np.minimum(1, 0.029 / np.linalg.norm(delta, axis=1, keepdims=True))
    c = scene.p + scene.r.apply(scene.com + delta * blend(t, 6, 14)[:, None])
    r = rot(smooth(continuous(quat(scene.r * dr)), 1.32))
    p = smooth(c, 1.2) - r.apply(scene.com)
    # The two wrists meet around a common pose, accounting for sliding in the left grasp.
    shift = np.array([0.003, -0.020, 0.009])
    turn = Rot.from_rotvec([-0.14, -0.045, -0.31])
    slide = np.array([-0.003, -0.063, 0.007])
    slip = Rot.from_rotvec([-0.08, 0.01, -0.095])
    c0 = scene.p + scene.r.apply(scene.com)
    before = turn * slip.inv()
    left = shift - before.apply(slide)
    for i in range(2):
        if i == 0:
            rv2 = before.as_rotvec()
            weight = blend(t, 102, 115)
            pos = left
            lift = 0.011 * blend(t, 68, 99)
        else:
            rv2 = turn.as_rotvec()
            weight = 1 - blend(t, 116, 127)
            pos = shift
            lift = 0.010 * blend(t, 121, 152)
        desired = smooth(c0 + scene.r.apply(pos), 1.0)
        angle = rot(smooth(continuous(quat(scene.r * Rot.from_rotvec(rv2))), 1.2))
        theta = (r.inv() * angle).as_rotvec() * weight[:, None]
        ri = r * Rot.from_rotvec(theta)
        ci = p + r.apply(scene.com) + scene.r.apply([0, 1, 0]) * lift[:, None]
        pi = (1 - weight[:, None]) * ci + weight[:, None] * desired - ri.apply(scene.com)
        if i == 0:
            lp, lr = pi, ri
        else:
            rp, rr = pi, ri
    correction = blend(t, 115, 119) * blend(t, 132, 123)
    rp += rr.apply([0.0, 0.003, -0.008]) * correction[:, None]
    return lp, lr, rp, rr


def keyframes(h: Hand, q: np.ndarray, p: np.ndarray, r: Rot) -> np.ndarray:
    ref = h.scene.ref[h.i]
    path = np.array([transform(q, ri, pi) for ri, pi in zip(r, p)])
    t = np.arange(len(path))
    if h.i == 0:
        path[:7, :3] += (1 - blend(t[:7], 0, 6))[:, None] * r[:7].apply([0.002, 0.026, -0.034])
        start = free_motion(h, range(4, -1, -1), path[5], ref)[::-1]
        mix = (0.7 * blend(t[:5], 5, 0))[:, None]
        start[:, 3:7] *= np.sign(np.sum(path[:5, 3:7] * start[:, 3:7], axis=1))[:, None]
        path[:5] += mix * (start - path[:5])
        path[117:] = free_motion(h, range(117, len(t)), path[116], ref)
    else:
        path[:116] = free_motion(h, range(115, -1, -1), path[116], ref)[::-1]
        for i in range(110, 116):
            approach = q.copy()
            approach[:3] += [0, 0.002, -0.009 * (116 - i)]
            approach[7:12] += np.array([-0.10, -0.14, -0.18, -0.08, -0.07]) * min(1, (116 - i) * 0.5)
            approach[[14, 18, 22, 27]] -= 0.20 * min(1, (116 - i) * 0.5)
            pose = transform(approach, r[i], p[i])
            w = blend(i, 111, 115.6)
            pose[3:7] *= np.sign(path[i, 3:7] @ pose[3:7])
            path[i] += w * (pose - path[i])
    path[:, 3:7] = continuous(path[:, 3:7])
    path = smooth(path, 0.9)
    path[:, 3:7] = quat(rot(path[:, 3:7]))
    return path


def sample(path: np.ndarray, time: np.ndarray) -> np.ndarray:
    q = CubicSpline(np.arange(len(path)), path, bc_type="clamped")(time)
    q[:, 3:7] = quat(rot(q[:, 3:7]))
    return q


def dynamics(scene: Scene, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m, d = scene.m, scene.d
    vel = np.zeros((len(q), m.nv))
    for v, a, b in zip(vel[1:], q, q[1:]):
        mj.mj_differentiatePos(m, v, m.opt.timestep, a, b)
    acc = np.gradient(vel, axis=0) / m.opt.timestep
    force = np.zeros_like(vel)
    for pos, v, a, f in zip(q, vel, acc, force):
        d.qpos[:], d.qvel[:], d.qacc[:] = pos, v, a
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_comVel(m, d)
        mj.mj_rne(m, d, 1, f)

    return vel, force


def build(scene: Scene) -> dict:
    holds = [grasp(hand) for hand in scene.hands]
    p, r, rp, rr = carry_path(scene, holds)
    t = np.arange(10 * (len(p) - 1) + 1) / 10
    q = np.column_stack(
        [sample(np.c_[p, continuous(quat(r))], t)]
        + [
            sample(keyframes(scene.hands[0], holds[0], p, r), t),
            sample(keyframes(scene.hands[1], holds[1], rp, rr), t),
        ]
    )
    vel, force = dynamics(scene, q)
    u = np.zeros((len(t), 2, 28))
    for h, g in zip(scene.hands, holds):
        i = h.i
        v, f = vel[:, h.v], force[:, h.v].copy()
        load = blend(t, 5, 9) * (1 - blend(t, 116, 121)) if i == 0 else blend(t, 116, 121)
        close = blend(t, 4, 6) * (1 - blend(t, 115.5, 117)) if i == 0 else blend(t, 114.5, 116)
        # The scene already compensates hand gravity, but the payload still loads the wrist.
        mass = scene.m.body_subtreemass[h.ids[0] - 1]
        f[:, 2] -= mass * 9.81
        f[:, :3] += force[:, :3] * load[:, None]
        u[:, i, :3] = q[:, h.q][:, :3] + (f[:, :3] + 62.42 * v[:, :3]) / 300
        u[:, i, 3:6] = (f[:, 3:6] + 4.06 * v[:, 3:6]) / 20
        kp = scene.m.actuator_gainprm[h.ctrl, 0]
        kd = -scene.m.actuator_biasprm[h.ctrl, 2]
        fingers = q[:, h.q][:, 7:] + (f[:, 6:] + kd * v[:, 6:]) / kp
        local = rot(q[:, 3:7]).inv().apply(force[:, :3])
        bias = grip(h, g, force[:, 3:6], local)
        u[:, i, 6:] = (fingers + close[:, None] * bias).clip(*h.limits)
        q[:, h.q][:, 7:] = q[:, h.q][:, 7:].clip(*h.limits)
    return {"q": q, "vel": vel, "u": u}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("plan.npz"))
    args = parser.parse_args()
    np.savez_compressed(args.output, **build(Scene(args.task)))
