"""Local MuJoCo replica of the evaluation loop (nominal physics, no DR) for fast tuning.

Pose servo as in the bench (qfrc_applied spring-damper on the free wrist), finger position actuators, controller
period = control_ticks physics steps. Reports per-frame object/hinge error against the reference.
"""

import sys

import mujoco
import numpy as np

import h2r_io
from controller import PlanPolicy, ObjectFeedback


def simulate(task_dir, plan, params, frames=None, verbose=True, seed=0, push=0.0):
    task = h2r_io.load_task(task_dir)
    m = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    d = mujoco.MjData(m)
    servos = task.robot.semantics["pose_servos"]
    pol = PlanPolicy(plan, servos, params)
    names = list(task.robot.semantics["joint_names"])
    act = {m.actuator(a).trnid[0]: a for a in range(m.nu)}
    jid = {n: m.joint(n).id for n in names}
    demo = task.demo
    bpos, bquat = demo.part_pose("bottom")
    hinge_ref = demo.arrays["joint_hinge_rad"]
    hq = m.joint("object_hinge").qposadr[0]
    obj = m.joint("object_bottom_free").qposadr[0]
    ctrl_lo, ctrl_hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]

    fb = ObjectFeedback(params)
    use_fb = bool(params.get("fb_kp", 0.0))

    def targets(t):
        out = {}
        corr = None
        if use_fb:
            rp, rq = pol.object_reference(t)
            corr = fb.correction(t, rp, rq, d.qpos[obj:obj + 7].copy())
        for s in pol.sides:
            out[f"{s}_wrist_joint"] = pol.wrist_target(s, t + params["lead_s"], corr)
            out.update(pol.finger_targets(s, t + params["lead_s"]))
        return out

    tg = targets(0.0)
    for s in pol.sides:
        f = pol.ff[s]
        tg[f"{s}_wrist_joint"] = list(f["pos"][0]) + list(f["quat"][0])
    for n, v in tg.items():
        j = m.joint(n)
        if n.endswith("wrist_joint"):
            d.qpos[j.qposadr[0]:j.qposadr[0] + 7] = v
        else:
            d.qpos[j.qposadr[0]] = v
    mujoco.mj_forward(m, d)
    T = len(plan["time_s"]) if frames is None else frames
    end_tick = (T - 1) * 10
    rng = np.random.default_rng(seed)
    from retarget import HandIK, human_keypoints, TIP_INDICES
    hk = {s: (HandIK(m, s, names).bodies, human_keypoints(demo.arrays, s)) for s in pol.sides}
    errs = []
    herrs = []
    rel, err = np.zeros(4), np.zeros(3)
    tick = 0
    while tick <= end_tick:
        if tick % params["control_ticks"] == 0:
            tg = targets(tick * m.opt.timestep) if tick else tg
            for n, v in tg.items():
                if not n.endswith("wrist_joint"):
                    a = act.get(jid[n])
                    if a is not None:
                        d.ctrl[a] = np.clip(v, ctrl_lo[a], ctrl_hi[a])
        if tick % 10 == 0:
            f = tick // 10
            pe = np.linalg.norm(d.qpos[obj:obj + 3] - bpos[f])
            dq = abs(float(np.dot(d.qpos[obj + 3:obj + 7], bquat[f])))
            ang = 2 * np.arccos(min(1.0, dq))
            errs.append((pe, ang, d.qpos[hq] - hinge_ref[f]))
            row = []
            for s_, (bodies, tgt) in hk.items():
                dd = np.linalg.norm(d.xpos[bodies] - tgt[f], axis=1)
                row += [dd.mean(), dd[TIP_INDICES].mean()]
            herrs.append(row)
            if pe > 1.0:
                break
        d.qfrc_applied[:] = 0
        if push > 0 and tick % 300 == 150:
            d.xfrc_applied[m.body("object_bottom").id, :3] = rng.normal(0, push, 3)
        elif tick % 300 == 160:
            d.xfrc_applied[:] = 0
        for s in pol.sides:
            name = f"{s}_wrist_joint"
            j = m.joint(name)
            q, v = j.qposadr[0], j.dofadr[0]
            tgt = np.asarray(tg[name], float)
            sv = servos[name]
            qq = d.qpos[q + 3:q + 7] / np.linalg.norm(d.qpos[q + 3:q + 7])
            mujoco.mju_mulQuat(rel, qq * [1, -1, -1, -1], tgt[3:] / np.linalg.norm(tgt[3:]))
            mujoco.mju_quat2Vel(err, -rel if rel[0] < 0 else rel, 1.0)
            d.qfrc_applied[v:v + 3] = sv["kp_translation"] * (tgt[:3] - d.qpos[q:q + 3]) - sv["kd_translation"] * d.qvel[v:v + 3]
            d.qfrc_applied[v + 3:v + 6] = sv["kp_rotation"] * err - sv["kd_rotation"] * d.qvel[v + 3:v + 6]
        mujoco.mj_step(m, d)
        tick += 1
    errs = np.array(errs)
    simulate.hand_errors = np.array(herrs)
    if verbose:
        for i in range(0, len(errs), 30):
            print(i, np.round(errs[i], 3))
    return errs
