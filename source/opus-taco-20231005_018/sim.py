"""Local nominal MuJoCo rollout of the controller (development only; the official bench is authoritative).

Mirrors the bench's floating-root pose servo (spring-damper via qfrc_applied) and position finger actuators, and
reports per-frame object surface/orientation errors and hand keypoint/fingertip errors on the 30 Hz grid.
"""

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

import ik


def carriage_inertia(model, side):
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    M = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, d, M)
    v = model.jnt_dofadr[model.joint(f"{side}_wrist_joint").id]
    return float(np.mean(np.diag(M[v + 3:v + 6, v + 3:v + 6]))), float(M[v, v])


def rollout(task_path, ctrl, init_robot, init_obj, T_end, servos, control_dt=0.01, perturb=None, action_lag_seed=None):
    """ctrl(t, obs) -> dict(side -> (pos, quat, q)); returns recorded arrays at 30 Hz."""
    m = mujoco.MjModel.from_xml_path(str(task_path / "scene.xml"))
    if perturb:
        perturb(m)
    d = mujoco.MjData(m)
    hands = {s: ik.HandModel(m, s) for s in ("left", "right")}
    for name, pose in init_obj.items():
        a = m.jnt_qposadr[m.joint(f"object_{name}_free").id]
        d.qpos[a:a + 7] = pose
    for s, (p, q, f) in init_robot.items():
        h = hands[s]
        d.qpos[h.wadr:h.wadr + 3] = p; d.qpos[h.wadr + 3:h.wadr + 7] = q; d.qpos[h.fadr] = f
    act = {m.actuator(i).name[:-5]: i for i in range(m.nu)}
    mujoco.mj_forward(m, d)
    ts = m.opt.timestep
    n_sub = int(round(control_dt / ts))
    n_total = int(round(T_end / ts))
    rec = {"t": [], "qpos": []}
    targets = None
    pending = []
    rel, err = np.empty(4), np.empty(3)
    for k in range(n_total + 1):
        if k % 10 == 0:
            rec["t"].append(k * ts); rec["qpos"].append(d.qpos.copy())
            cs = []
            for c in d.contact[:d.ncon]:
                b1, b2 = m.body(m.geom_bodyid[c.geom[0]]).name, m.body(m.geom_bodyid[c.geom[1]]).name
                if "object" in b1 or "object" in b2 or b1 == "world" or b2 == "world":
                    cs.append((b1, b2))
            rec.setdefault("contacts", []).append(cs)
        if k == n_total:
            break
        if k % n_sub == 0:
            obs = {"qpos": d.qpos.copy(), "hands": hands}
            new = ctrl(k * ts, obs)
            if action_lag_seed is not None and targets is not None:
                rng_lag = getattr(rollout, "_rng", None)
                if rng_lag is None or getattr(rollout, "_seed", None) != action_lag_seed:
                    rollout._rng = np.random.default_rng(action_lag_seed); rollout._seed = action_lag_seed
                pending.append((k + int(rollout._rng.integers(0, 2)) * 5, new))
            else:
                pending.append((k, new))
        while pending and k >= pending[0][0]:
            targets = pending.pop(0)[1]
            for s, (p, q, f) in targets.items():
                for n, v in zip(hands[s].fnames, f):
                    d.ctrl[act[n]] = v
        for s, (p, q, f) in targets.items():
            sv = servos[f"{s}_wrist_joint"]
            j = m.joint(f"{s}_wrist_joint"); qa, va = int(j.qposadr[0]), int(j.dofadr[0])
            quat = d.qpos[qa + 3:qa + 7] / np.linalg.norm(d.qpos[qa + 3:qa + 7])
            mujoco.mju_mulQuat(rel, quat * [1, -1, -1, -1], np.asarray(q, float))
            mujoco.mju_quat2Vel(err, -rel if rel[0] < 0 else rel, 1.0)
            d.qfrc_applied[va:va + 3] = sv["kp_translation"] * (p - d.qpos[qa:qa + 3]) - sv["kd_translation"] * d.qvel[va:va + 3]
            d.qfrc_applied[va + 3:va + 6] = sv["kp_rotation"] * err - sv["kd_rotation"] * d.qvel[va + 3:va + 6]
        mujoco.mj_step(m, d)
    return m, {k: (v if k == "contacts" else np.array(v)) for k, v in rec.items()}, hands


def score(m, rec, hands, spec_dir, demo):
    pts = np.load(spec_dir / "surface_points.npz")["points"]
    g = np.load(spec_dir / "grid_reference.npz")
    poses = g["poses"]
    n = min(len(rec["qpos"]), len(poses))
    out = {}
    for k, name in enumerate(["tool", "target"]):
        a = m.jnt_qposadr[m.joint(f"object_{name}_free").id]
        se, oe = [], []
        for t in range(n):
            qa = rec["qpos"][t][a:a + 7]
            ra, rr = R.from_quat(qa[3:], scalar_first=True), R.from_quat(poses[t, k, 3:], scalar_first=True)
            se.append(np.linalg.norm(ra.apply(pts[k]) + qa[:3] - rr.apply(pts[k]) - poses[t, k, :3], axis=1).mean())
            oe.append(np.degrees((ra * rr.inv()).magnitude()))
        out[name] = (np.array(se), np.array(oe))
    for s in ("left", "right"):
        h = hands[s]; ref = g[f"hand_{s}_keypoints_m"]
        ke, fe = [], []
        for t in range(n):
            qp = rec["qpos"][t]
            kp = h.keypoints(qp[h.wadr:h.wadr + 3], qp[h.wadr + 3:h.wadr + 7], qp[h.fadr])
            dd = np.linalg.norm(kp - ref[t], axis=1)
            ke.append(dd.mean()); fe.append(dd[list(ik.TIP_IDX)].mean())
        out[s] = (np.array(ke), np.array(fe))
    return out


def summary(out):
    lines = []
    ok = True
    for name in ("tool", "target"):
        se, oe = out[name]
        ok &= se.max() <= 0.05 and oe.max() <= 30
        lines.append(f"{name}: surf max {se.max():.3f} @{se.argmax()} ori max {oe.max():.1f} @{oe.argmax()}")
    for s in ("left", "right"):
        ke, fe = out[s]
        ok &= ke.max() <= 0.04 and fe.max() <= 0.03
        lines.append(f"{s}: kp max {ke.max():.3f} @{ke.argmax()} tip max {fe.max():.3f} @{fe.argmax()}")
    return ok, " | ".join(lines)
