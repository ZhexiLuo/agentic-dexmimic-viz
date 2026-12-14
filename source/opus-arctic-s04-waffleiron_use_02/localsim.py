"""Local MuJoCo replica of the evaluation loop (nominal physics, no DR) for fast development checks.

Applies the bench's pose-servo law through qfrc_applied, finger targets through the position actuators,
and reports per-frame object/hinge/keypoint errors against the reference (approximate scoring).
"""
import numpy as np
import mujoco

from retarget import HandIK, MANO_KEYPOINT_INDICES, TIP_COLUMNS


def simulate(task, scene_xml, make_controller, control_dt=1 / 30, seconds=None, sides=("left", "right"),
             push=None, verbose=True, obs_lag=2, seed=0):
    m = mujoco.MjModel.from_xml_path(scene_xml)
    d = mujoco.MjData(m)
    sem = task.robot.semantics
    names = sem["joint_names"]
    units = sem["joint_units"]
    controls = ["pose" if u == "pose_wxyz" else "position" for u in units]
    ctrl = make_controller(names, controls, sem["pose_servos"])
    demo = task.demo
    # initial object state
    st = task.initial_object_state
    for root, pose in st["object_roots"].items():
        j = m.joint(demo.objects[root].root_joint)
        d.qpos[j.qposadr[0]:j.qposadr[0] + 7] = pose
    for jn, v in st["object_joints"].items():
        d.qpos[m.joint("object_" + jn).qposadr[0]] = v
    init = ctrl.initial()
    act = {m.actuator(i).name: i for i in range(m.nu)}

    def apply_targets(tg):
        for n, v in tg.items():
            if n + "_ctrl" in act:
                d.ctrl[act[n + "_ctrl"]] = v

    for n in names:
        j = m.joint(n)
        if j.type[0] == 0:
            d.qpos[j.qposadr[0]:j.qposadr[0] + 7] = init[n]
        else:
            d.qpos[j.qposadr[0]] = init[n]
    pose_targets = {n: np.array(init[n]) for n in names if len(np.atleast_1d(init[n])) == 7}
    apply_targets(init)
    mujoco.mj_forward(m, d)
    dt = m.opt.timestep
    steps = int(round(control_dt / dt))
    end = demo.time_s[-1] if seconds is None else seconds
    n_ticks = int(round(end / dt))
    bodies = {p: m.body(f"object_{p}").id for p in demo.part_order}
    ref = {p: demo.part_pose(p) for p in demo.part_order}
    hinge_ref = np.asarray(demo.arrays["joint_hinge_rad"])
    hinge_adr = m.joint("object_hinge").qposadr[0]
    iks = {s: HandIK(m, s, sem["hands"][s]["fingers"]["joints"], sem["hands"][s]["wrist_body"]) for s in sides}
    kp_ref = {s: np.asarray(demo.hands[s].joints_m)[:, MANO_KEYPOINT_INDICES] for s in sides}
    log = []
    tick = 0
    relative, error = np.empty(4), np.empty(3)

    def robot_q():
        out = []
        for n in names:
            j = m.joint(n)
            a = j.qposadr[0]
            out.extend(d.qpos[a:a + 7] if j.type[0] == 0 else [d.qpos[a]])
        return np.array(out)

    def record():
        f = int(round(tick * dt * 30))
        if f >= len(demo.time_s) or abs(tick * dt * 30 - f) > 1e-6:
            return
        row = {"f": f, "qpos": d.qpos.copy()}
        for p, b in bodies.items():
            row[f"pos_{p}"] = np.linalg.norm(d.xpos[b] - ref[p][0][f])
            q = d.xquat[b]
            dq = abs(np.dot(q, ref[p][1][f]))
            row[f"ang_{p}"] = np.degrees(2 * np.arccos(min(1, dq)))
        row["hinge"] = np.degrees(abs(d.qpos[hinge_adr] - hinge_ref[f]))
        for s in sides:
            kp = d.xpos[iks[s].bodies]
            e = np.linalg.norm(kp - kp_ref[s][f], axis=-1)
            row[f"kp_{s}"] = e.mean()
            row[f"tip_{s}"] = e[list(TIP_COLUMNS)].mean()
        log.append(row)

    hist = []
    bias = np.random.default_rng(seed).uniform(-0.0025, 0.0025, 3)
    record()
    while tick < n_ticks:
        t = tick * dt
        oj = m.joint("object_bottom_free").qposadr[0]
        hist.append((robot_q(), d.qpos[oj:oj + 7].copy() + np.r_[bias, 0, 0, 0, 0], float(d.qpos[hinge_adr])))
        rq, ob, hg = hist[max(0, len(hist) - 1 - obs_lag)]
        tg = ctrl.targets(t + control_dt, rq, control_dt, ob, hg)
        apply_targets(tg)
        for n in pose_targets:
            pose_targets[n] = np.array(tg[n])
        for _ in range(steps):
            for n, target in pose_targets.items():
                s = sem["pose_servos"][n]
                j = m.joint(n)
                q, v = j.qposadr[0], j.dofadr[0]
                quat = d.qpos[q + 3:q + 7] / np.linalg.norm(d.qpos[q + 3:q + 7])
                mujoco.mju_mulQuat(relative, quat * [1, -1, -1, -1], target[3:])
                mujoco.mju_quat2Vel(error, -relative if relative[0] < 0 else relative, 1.0)
                d.qfrc_applied[v:v + 3] = s["kp_translation"] * (target[:3] - d.qpos[q:q + 3]) - s["kd_translation"] * d.qvel[v:v + 3]
                d.qfrc_applied[v + 3:v + 6] = s["kp_rotation"] * error - s["kd_rotation"] * d.qvel[v + 3:v + 6]
            mujoco.mj_step(m, d)
            tick += 1
            record()
            if tick >= n_ticks:
                break
        if log and log[-1]["pos_bottom"] > 1.0:
            break
    keys = log[0].keys()
    arr = {k: np.array([r[k] for r in log]) for k in keys}
    if verbose:
        summarize(arr)
    return arr


def summarize(arr):
    for k, v in arr.items():
        if k in ("f", "qpos"):
            continue
        i = int(np.argmax(v))
        print(f"{k:12s} mean {v.mean():.4f} max {v.max():.4f} @frame {arr['f'][i]}")
