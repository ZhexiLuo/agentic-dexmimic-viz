"""Plan construction: IK retargeting of both hands, grasp-closure offsets, and time sampling."""

import mujoco
import numpy as np

from retarget_ik import ik_model, retarget


def _smooth(x, k):
    if k <= 1:
        return x
    pad = k // 2
    xp = np.concatenate([np.repeat(x[:1], pad, 0), x, np.repeat(x[-1:], pad, 0)], 0)
    ker = np.ones(k) / k
    return np.stack([np.convolve(xp[:, i], ker, mode="valid") for i in range(x.shape[1])], 1)


def object_motion_window(task, part, speed_thresh=0.01):
    """First/last reference time where the part moves faster than `speed_thresh` m/s."""
    t = np.asarray(task.demo.time_s)
    pos, _ = task.demo.part_pose(part)
    v = np.linalg.norm(np.gradient(np.asarray(pos), t, axis=0), axis=1)
    idx = np.nonzero(v > speed_thresh)[0]
    return float(t[idx[0]]), float(t[idx[-1]])


def grip_profile(t, t_on, t_off, ramp):
    a = np.clip((t - (t_on - ramp)) / ramp, 0, 1)
    b = np.clip(((t_off + ramp) - t) / ramp, 0, 1)
    s = np.minimum(a, b)
    return s * s * (3 - 2 * s)


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _quat_exp(r):
    a = np.linalg.norm(r)
    if a < 1e-12:
        return np.array([1.0, 0, 0, 0])
    return np.concatenate([[np.cos(a / 2)], np.sin(a / 2) * r / a])


def _quat_log(q):
    q = q if q[0] >= 0 else -q
    v = np.linalg.norm(q[1:])
    if v < 1e-12:
        return np.zeros(3)
    return 2 * np.arctan2(v, q[0]) * q[1:] / v


def wrist_feedforward(P, t, tv, ta, tv_rot, ta_rot, k):
    """Command for a critically damped pose servo (m x'' = kp (u - x) - kd x'): u = x + kd/kp v + m/kp a."""
    out = P.copy()
    x = _smooth(P[:, :3], k)
    v = np.gradient(x, t, axis=0)
    a = np.gradient(_smooth(v, k), t, axis=0)
    out[:, :3] = P[:, :3] + tv * v + ta * a
    # world angular velocity from quaternion differences
    n = len(P)
    w = np.zeros((n, 3))
    for i in range(n - 1):
        qi = P[i, 3:] * np.array([1, -1, -1, -1])
        w[i] = _quat_log(_quat_mul(P[i + 1, 3:], qi)) / (t[i + 1] - t[i])
    w[-1] = w[-2]
    w = _smooth(w, k)
    al = np.gradient(w, t, axis=0)
    for i in range(n):
        out[i, 3:] = _quat_mul(_quat_exp(tv_rot * w[i] + ta_rot * al[i]), P[i, 3:])
    return out


def build_plan(task, cfg):
    model = ik_model(mujoco.MjModel.from_xml_path(str(task.scene_xml)))
    sem = task.robot.semantics
    t = np.asarray(task.demo.time_s, float)
    plan = {"time": t, "joints": {}, "obj_ref": {n: tuple(np.asarray(a) for a in task.demo.part_pose(n))
                                                  for n in task.demo.part_order}}
    for side in ("left", "right"):
        fj = sem["hands"][side]["fingers"]["joints"]
        if side in task.hand_sides:
            ga = cfg.get("grasp", {}).get(side)
            grasp = None
            if ga:
                t_on, t_off = object_motion_window(task, ga["part"])
                grasp = (ga["part"], t_on - ga.get("pre", 0.3), (t_off + ga["post"]) if "post" in ga else 1e9, ga.get("allow", 0.006))
            ikc = dict(cfg.get("ik", {}))
            ikc["anchor"] = ikc.pop(f"anchor_{side}", None)
            P, F, ek, et = retarget(model, task.demo, side, fj, ikc, grasp)
            plan.setdefault("ik_error", {})[side] = (ek, et)
        else:  # parked hand (not used by this task)
            P = np.tile([0.0, -0.6 if side == "left" else 0.6, 1.2, 1, 0, 0, 0], (len(t), 1))
            F = np.zeros((len(t), len(fj)))
        k = int(cfg.get("smooth", 1))
        P[:, :3] = _smooth(P[:, :3], k)
        F = _smooth(F, k)
        # quaternion sign continuity
        for i in range(1, len(P)):
            if np.dot(P[i, 3:], P[i - 1, 3:]) < 0:
                P[i, 3:] *= -1
        P[:, 3:] = _smooth(P[:, 3:], k)
        P[:, 3:] /= np.linalg.norm(P[:, 3:], axis=1, keepdims=True)
        g = cfg.get("grip", {}).get(side)
        if g:
            if g.get("part"):
                t_on, t_off = object_motion_window(task, g["part"])
            else:
                t_on, t_off = g["t_on"], g["t_off"]
            t_on += g.get("on_offset", 0.0)
            t_off += g.get("off_offset", 0.0)
            prof = grip_profile(t, t_on, t_off, g.get("ramp", 0.4))
            lo = np.array([model.joint(n).range[0] for n in fj])
            hi = np.array([model.joint(n).range[1] for n in fj])
            for j, n in enumerate(fj):
                suffix = n[len(side) + 1:]
                d = g["delta"].get(suffix, 0.0)
                if d:
                    F[:, j] = np.clip(F[:, j] + prof * d, lo[j], hi[j])
            plan.setdefault("grip_window", {})[side] = (t_on, t_off)
            if g.get("lift_dz"):
                lift = grip_profile(t, t_on + g.get("lift_on", 0.0), t_off + g.get("lift_off", 0.0),
                                    g.get("lift_ramp", 0.3))
                P[:, 2] += lift * g["lift_dz"]
        dz = cfg.get("wrist_offset", {}).get(side)
        if dz:
            P[:, :3] += np.asarray(dz)
        plan.setdefault("ref", {})[f"{side}_wrist_joint"] = P.copy()
        ff = cfg.get("feedforward")
        if ff:
            P = wrist_feedforward(P, t, ff["tv"], ff["ta"], ff.get("tv_rot", ff["tv"]), ff.get("ta_rot", ff["ta"]),
                                  int(ff.get("smooth", 5)))
        plan["joints"][f"{side}_wrist_joint"] = P
        for j, n in enumerate(fj):
            plan["joints"][n] = F[:, j]
    return plan


def sample_plan(plan, time_s, key="joints"):
    t = plan["time"]
    x = float(np.clip(time_s, t[0], t[-1]))
    i = int(np.clip(np.searchsorted(t, x) - 1, 0, len(t) - 2))
    a = (x - t[i]) / (t[i + 1] - t[i])
    out = {}
    for n, v in plan[key].items():
        if v.ndim == 2:
            p = (1 - a) * v[i] + a * v[i + 1]
            p[3:] /= np.linalg.norm(p[3:])
            out[n] = p
        else:
            out[n] = (1 - a) * v[i] + a * v[i + 1]
    return out
