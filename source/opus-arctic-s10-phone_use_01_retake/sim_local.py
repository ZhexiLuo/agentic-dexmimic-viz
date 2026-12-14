"""Local MuJoCo replica of the evaluation loop (nominal physics, no DR) for fast development checks."""

import json
import pathlib

import numpy as np
import mujoco

from keypoint_ik import keypoint_body_names


def quat_to_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


import os
DEBUG_FRAMES = [int(v) for v in os.environ.get('DBGF', '').split(',') if v]


def simulate(task_dir, plan, servos, ref, surface_points, control_dt=1 / 60, ff=1.0, verbose=True,
             perturb=None, seed=0):
    task_dir = pathlib.Path(task_dir)
    model = mujoco.MjModel.from_xml_path(str(task_dir / "scene.xml"))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)
    if perturb:
        # Crude DR stand-in: friction and object mass scaling.
        obj_geoms = [g for g in range(model.ngeom) if model.body(model.geom_bodyid[g]).name.startswith("object_")]
        model.geom_friction[obj_geoms, 0] *= perturb.get("friction", 1.0)
        for b in ("object_bottom", "object_top"):
            model.body_mass[model.body(b).id] *= perturb.get("mass", 1.0)
    sides = plan.sides
    act = {model.actuator(i).name[:-5]: i for i in range(model.nu)}
    # Initial state.
    init = plan.targets(0.0, ff=0.0)
    for s in sides:
        a = plan.wq[s]
        data.qpos[a:a + 7] = init[f"{s}_wrist_joint"]
    for n, v in init.items():
        if n in act:
            data.qpos[model.joint(n).qposadr[0]] = v
    obj = json.loads((task_dir / "compiled.json").read_text())
    jb = model.joint("object_bottom_free")
    ios = plan.initial_object_state
    data.qpos[jb.qposadr[0]:jb.qposadr[0] + 7] = ios["object_roots"]["bottom"]
    data.qpos[model.joint("object_hinge").qposadr[0]] = ios["object_joints"]["hinge"]
    mujoco.mj_forward(model, data)
    steps = int(round(control_dt / model.opt.timestep))
    ref_t = ref["time_s"]
    kp_bodies = {s: [model.body(n).id for n in keypoint_body_names(s)] for s in sides}
    parts = [model.body("object_bottom").id, model.body("object_top").id]
    hinge_adr = model.joint("object_hinge").qposadr[0]
    rec = []
    t = 0.0
    next_rec = 0
    T_end = ref_t[-1]
    while True:
        # Record at reference frames.
        while next_rec < len(ref_t) and ref_t[next_rec] <= t + 1e-9:
            k = next_rec
            pts = []
            for i, b in enumerate(parts):
                R = data.xmat[b].reshape(3, 3)
                Rr = quat_to_mat(ref["poses"][k, i, 3:])
                p = data.xpos[b] + surface_points[i] @ R.T
                pr = ref["poses"][k, i, :3] + surface_points[i] @ Rr.T
                pts.append(np.linalg.norm(p - pr, axis=1).mean())
            ang = []
            for i, b in enumerate(parts):
                rel = quat_to_mat(ref["poses"][k, i, 3:]).T @ data.xmat[b].reshape(3, 3)
                ang.append(np.degrees(np.arccos(np.clip((np.trace(rel) - 1) / 2, -1, 1))))
            hinge_err = np.degrees(abs(data.qpos[hinge_adr] - ref["joints"][k, 0]))
            he = {}
            for s in sides:
                e = np.linalg.norm(data.xpos[kp_bodies[s]] - ref[f"hand_{s}_keypoints_m"][k], axis=1)
                he[s] = (e.mean(), e[[4, 8, 12, 16, 20]].mean())
            nc = sum(1 for c in data.contact[:data.ncon] if (model.body(model.geom_bodyid[c.geom1]).name.startswith("object") or model.body(model.geom_bodyid[c.geom2]).name.startswith("object")))
            if k in DEBUG_FRAMES:
                f6 = np.zeros(6); agg = {}
                for ci, c in enumerate(data.contact[:data.ncon]):
                    b1, b2 = model.body(model.geom_bodyid[c.geom1]).name, model.body(model.geom_bodyid[c.geom2]).name
                    if b1.startswith("object") == b2.startswith("object"):
                        continue
                    mujoco.mj_contactForce(model, data, ci, f6)
                    hb = b2 if b1.startswith("object") else b1
                    agg[hb] = agg.get(hb, 0) + f6[0]
                print(k, {a: round(b, 2) for a, b in sorted(agg.items())})
            rec.append((k, np.mean(pts), max(ang), hinge_err, he, data.xpos[parts[0]].copy(), nc, data.qpos[hinge_adr], data.qpos.copy()))
            next_rec += 1
        if t >= T_end - 1e-9:
            break
        ob = data.qpos[jb.qposadr[0]:jb.qposadr[0] + 7].copy()
        tg = plan.targets(t, ff=ff, obj_obs=ob)
        for n, i in act.items():
            lo, hi = model.actuator_ctrlrange[i]
            data.ctrl[i] = np.clip(tg[n], lo, hi)
        for _ in range(steps):
            for s in sides:
                sv = servos[f"{s}_wrist_joint"]
                j = model.joint(f"{s}_wrist_joint")
                q, v = int(j.qposadr[0]), int(j.dofadr[0])
                target = np.asarray(tg[f"{s}_wrist_joint"])
                quat = data.qpos[q + 3:q + 7] / np.linalg.norm(data.qpos[q + 3:q + 7])
                rel = np.zeros(4)
                mujoco.mju_mulQuat(rel, quat * [1, -1, -1, -1], target[3:])
                err = np.zeros(3)
                mujoco.mju_quat2Vel(err, -rel if rel[0] < 0 else rel, 1.0)
                data.qfrc_applied[v:v + 3] = sv["kp_translation"] * (target[:3] - data.qpos[q:q + 3]) \
                    - sv["kd_translation"] * data.qvel[v:v + 3]
                data.qfrc_applied[v + 3:v + 6] = sv["kp_rotation"] * err - sv["kd_rotation"] * data.qvel[v + 3:v + 6]
            if perturb and perturb.get("force", 0) > 0 and rng.random() < 0.002:
                pass
            mujoco.mj_step(model, data)
        t += control_dt
    return rec


def summarize(rec, sides=("left", "right"), every=30):
    fail = None
    for k, se, ang, he_, hh, *_ in rec:
        ok = se <= 0.05 and ang <= 30 and he_ <= 30 and all(hh[s][0] <= 0.04 and hh[s][1] <= 0.03 for s in sides)
        if not ok and fail is None:
            fail = k
    se = np.array([r[1] for r in rec]); an = np.array([r[2] for r in rec]); hj = np.array([r[3] for r in rec])
    kp = np.array([[r[4][s][0] for s in sides] for r in rec]); tp = np.array([[r[4][s][1] for s in sides] for r in rec])
    print(f"first fail frame {fail}; max surf {se.max():.3f} (frame {se.argmax()}), max ang {an.max():.1f} "
          f"(frame {an.argmax()}), max hinge {hj.max():.1f} (frame {hj.argmax()}), max kp {kp.max(0).round(3)}, "
          f"max tip {tp.max(0).round(3)} (frames {tp.argmax(0)})")
    return fail, se, an, hj, kp, tp
