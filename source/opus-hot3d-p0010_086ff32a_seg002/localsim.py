"""Nominal (no-DR) MuJoCo replica of the bench rollout used for offline planning checks.

Implements the vw_free pose servo as an applied wrench on each wrist carriage (as in the bench viewer),
finger position actuators from the task model, and runs a Controller from main.py in closed loop.
"""

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

import h2r_io


def simulate(task, ctl, t_end=None, log=None):
    m = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    d = mujoco.MjData(m)
    names = ctl.names
    layout = h2r_io.joint_layout(task.robot.semantics)
    servos = task.robot.semantics["pose_servos"]
    radr = {}
    for n in names:
        j = m.joint(n)
        radr[n] = (int(j.qposadr[0]), int(j.dofadr[0]))
    act = {m.actuator(i).name.replace("_ctrl", ""): i for i in range(m.nu)}
    obj = task.initial_object_state["object_roots"]["target"]
    oadr = int(m.joint("object_target_free").qposadr[0])
    d.qpos[oadr:oadr + 7] = obj
    init = ctl.initial()
    for n, v in init.items():
        a, _ = radr[n]
        if isinstance(v, list):
            d.qpos[a:a + 7] = v
        else:
            d.qpos[a] = v
    mujoco.mj_forward(m, d)
    dt = m.opt.timestep
    T = t_end or ctl.plan["T"]
    nsub = int(round(ctl.p["control_dt_s"] / dt))
    nsteps = int(round(T / dt))
    rec_obj, rec_q = [], []
    target = init
    ob = m.body("object_target").id
    for k in range(nsteps + 1):
        if k % 10 == 0:
            rec_obj.append(d.qpos[oadr:oadr + 7].copy())
            rec_q.append(d.qpos.copy())
        if k == nsteps:
            break
        if k % nsub == 0:
            rq = np.zeros(sum(s[0].stop - s[0].start for s in layout.values()))
            for n in names:
                a, _ = radr[n]
                sl = layout[n][0]
                rq[sl] = d.qpos[a:a + (sl.stop - sl.start)]
            bodies = {"object_target": list(d.xpos[ob]) + list(d.xquat[ob])}
            target = ctl.targets(d.time, rq, bodies)
        d.qfrc_applied[:] = 0
        for n, v in target.items():
            a, va = radr[n]
            if isinstance(v, list):
                g = servos[n]
                pos = d.qpos[a:a + 3]; quat = d.qpos[a + 3:a + 7]
                f = g["kp_translation"] * (np.array(v[:3]) - pos) - g["kd_translation"] * d.qvel[va:va + 3]
                rel = (R.from_quat(quat, scalar_first=True).inv() * R.from_quat(v[3:], scalar_first=True)).as_rotvec()
                tq = g["kp_rotation"] * rel - g["kd_rotation"] * d.qvel[va + 3:va + 6]
                d.qfrc_applied[va:va + 3] = f
                d.qfrc_applied[va + 3:va + 6] = tq
            else:
                d.ctrl[act[n]] = v
        mujoco.mj_step(m, d)
        if log is not None and k % 30 == 0:
            log(k, m, d)
    return np.array(rec_obj), np.array(rec_q), m


def object_errors(task, rec_obj):
    p, q = task.demo.part_pose(task.demo.part_order[0])
    n = min(len(p), len(rec_obj))
    pe = np.linalg.norm(rec_obj[:n, :3] - p[:n], axis=1)
    re = (R.from_quat(rec_obj[:n, 3:], scalar_first=True).inv() * R.from_quat(q[:n], scalar_first=True)).magnitude()
    return pe, np.degrees(re)
