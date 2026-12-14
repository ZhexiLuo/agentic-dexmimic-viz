"""Local MuJoCo rollouts for offline grip optimization."""

import copy
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from plan import ORDER, Hand, rotation


def configure(task):
    global m, p, q, rot, ids, world
    m = mj.MjModel.from_xml_path(str(task.scene_xml))
    p, q = task.demo.part_pose("target")
    rot = rotation(q).as_matrix()
    ids = np.array([Hand(m, k).ids for k in (0, 1)])
    world = np.stack([task.demo.hands[s].joints_m[:, ORDER] for s in task.hand_sides], axis=1)


def scenario(path: Path, task, i: int):
    folder = path / f"seed-{100 + i}"
    a = json.loads((folder / "randomization.json").read_text())
    with np.load(path / "effective_physics.npz") as data:
        f = dict(data)
    model = copy.copy(m)
    for key in [
        "body_mass",
        "body_ipos",
        "body_inertia",
        "dof_damping",
        "dof_armature",
        "dof_frictionloss",
    ]:
        getattr(model, key)[:] = f[key][i]
    model.geom_friction[m.geom_contype > 0] = f["geom_friction"][i]
    model.actuator_gainprm[:, 0] = f["kp"][i]
    model.actuator_biasprm[:, 1] = -f["kp"][i]
    model.actuator_biasprm[:, 2] = -f["kd"][i]
    mj.mj_setConst(model, mj.MjData(model))
    with np.load(folder / "disturbance.npz") as data:
        wrench = np.repeat(data["wrench"][:, 0], 10, axis=0)
    wrench = np.vstack([wrench, wrench[-1]])
    for e in a["force_events"]:
        k = e["start_tick"]
        wrench[k : e["end_tick"], :3] += model.body_mass[1] * np.array(e["linear_acceleration"])
        wrench[k : e["end_tick"], 3:] += model.body_inertia[1] * np.array(e["angular_acceleration"])
    delay = np.full(2200, -1)
    for e in a["action_delays"]:
        delay[e["delivery_tick"]] = max(delay[e["delivery_tick"]], e["submitted_tick"])
    bias = np.array(
        [
            a["observation_bias"]["finger_joint_rad"][n]
            for n in task.robot.semantics["actuator_joint_names"]
        ]
    ).reshape(2, 22)
    return model, f["pose_servo_gains"][i], wrench, np.maximum.accumulate(delay), bias


def simulate(x, u, env=None, clip=False):
    model = m
    if env is not None:
        model, gains, wrenches, delay, bias = env
        idx = delay[: len(u)]
        u = u.copy()
        if clip:
            u[:, :, 7:] = u[:, :, 7:].clip(*model.actuator_ctrlrange[:22].T)
        u[:, :, 7:] -= bias
        u = u[idx.clip(0)]
        u[idx < 0] = x
        if clip:
            u[idx < 0, :, 7:] -= bias
        u = u.astype("f").astype(float)
        kt, dt, kr, dr = gains.T[:, :, None]
    else:
        kt, dt, kr, dr = 300, 62.42, 20, 4.066
    s = mj.MjData(model)
    s.qpos[:7] = np.r_[p[0], q[0]]
    s.qpos[7:] = x.ravel()
    n = (len(u) - 1) // 10 + 1
    out = np.empty((n, 65))
    pts = np.empty((n, 2, 21, 3))
    fc = np.zeros((n, 10))
    gidx = np.maximum(0, ((model.geom_bodyid - 2) % 34))
    gr = np.searchsorted([8, 14, 20, 26, 33], gidx) + 5 * (model.geom_bodyid >= 36)
    force = s.qfrc_applied[6:].reshape(2, 28)[:, :6]
    wr = s.qpos[7:].reshape(2, 29)[:, :7]
    v = s.qvel[6:].reshape(2, 28)[:, :6]
    ctrl = s.ctrl.reshape(2, 22)
    for i, tar in enumerate(u):
        ctrl[:] = tar[:, 7:]
        if env is not None:
            s.xfrc_applied[1] = wrenches[i]
        force[:, :3] = kt * (tar[:, :3] - wr[:, :3]) - dt * v[:, :3]
        mj.mju_subQuat(force[0, 3:], tar[0, 3:7], wr[0, 3:7])
        mj.mju_subQuat(force[1, 3:], tar[1, 3:7], wr[1, 3:7])
        force[:, 3:] = kr * force[:, 3:] - dr * v[:, 3:]
        if i % 10 == 0:
            k = i // 10
            out[k] = s.qpos
        mj.mj_step(model, s)
        if i % 10 == 0:
            pts[k] = s.xpos[ids]
            for c in s.contact:
                if 2 <= c.geom[0] <= 26 and c.geom[1] >= 27:
                    fc[k, gr[c.geom[1]]] += s.efc_force[c.efc_address]
            if np.linalg.norm(out[k, :3] - p[k]) > 0.085:
                break
    nf = k + 1
    diff = out[:nf, :3] - p[:nf]
    obj = (rotation(q[:nf]).inv() * rotation(out[:nf, 3:7])).as_rotvec()
    err = np.linalg.norm(pts[:nf] - world[:nf], axis=-1)
    return np.column_stack(
        (
            np.einsum("ij,ijk->ik", diff, rot[:nf]) * 1e3,
            obj * 57.3,
            err.mean(-1) * 1e3,
            err[:, :, 4::4].mean(-1) * 1e3,
            fc[:nf],
        )
    )
