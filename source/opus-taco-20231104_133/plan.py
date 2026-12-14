"""Build the control-rate plan from a sealed task package: MANO wrist poses and IK finger angles.

The human reference arrives on the demo's own 30 Hz grid.  The wrist pose is taken straight from the MANO
wrist of the demo (position plus rotation through the benchmark's wrist-axes correspondence); the 22 finger
joints per hand are solved by Gauss-Newton IK against the 21 benchmark hand keypoints.  Both are resampled
onto the control clock (300 Hz = one sample per physics step) with C1 interpolation.
"""

import numpy as np

from retarget import (Kinematics, MANO_KEYPOINT_INDICES, MANO_AXES_IN_WRIST_FRAME, quat_to_mat, mat_to_quat,
                      slerp)

CONTROL_HZ = 300.0


def load_reference(task):
    """Human wrist poses (world) and the 21 benchmark hand keypoints per hand, on the demo grid."""
    demo = task.demo
    ref = {}
    for side in task.hand_sides:
        hand = demo.hands[side]
        joints = np.asarray(hand.joints_m, float)            # (T, 21, 3): 16 MANO joints + five fingertips
        keypoints = joints[:, MANO_KEYPOINT_INDICES, :]      # wrist, then four per finger
        wrist_quat = np.asarray(hand.mano_quat[:, 0], float)  # MANO wrist rotation, wxyz, continuous sign
        R = np.array([quat_to_mat(q) for q in wrist_quat]) @ MANO_AXES_IN_WRIST_FRAME[side].T
        wrist_pose = np.concatenate([joints[:, 0, :], np.array([mat_to_quat(r) for r in R])], axis=1)
        ref[side] = dict(keypoints=keypoints, wrist_pose=wrist_pose)
    return ref, np.asarray(demo.time_s, float)


def smooth_time_series(x, hz, window_s=0.10):
    """Centered moving average over a short window: removes IK jitter without moving the motion."""
    n = max(1, int(round(window_s * hz)))
    if n <= 1 or len(x) < 3:
        return x
    if n % 2 == 0:
        n += 1
    half = n // 2
    pad = np.pad(x, ((half, half),) + ((0, 0),) * (x.ndim - 1), mode="edge")
    kernel = np.ones(n) / n
    return np.apply_along_axis(lambda c: np.convolve(c, kernel, mode="valid"), 0, pad)


def resample_quat(quat, src_time, dst_time):
    out = np.empty((len(dst_time), 4))
    for i, t in enumerate(dst_time):
        u = np.interp(t, src_time, np.arange(len(src_time)))
        i0 = int(np.floor(u))
        i1 = min(i0 + 1, len(src_time) - 1)
        out[i] = slerp(quat[i0], quat[i1], u - i0)
    return out


def catmull_rom(x, src_time, dst_time):
    """C1 cubic interpolation of a (T, D) series through its knots (Catmull-Rom tangents)."""
    T = len(src_time)
    u = np.interp(dst_time, src_time, np.arange(T))
    i0 = np.clip(np.floor(u).astype(int), 0, T - 1)
    f = (u - i0)[:, None]
    p0, p1 = x[np.clip(i0 - 1, 0, T - 1)], x[i0]
    p2, p3 = x[np.clip(i0 + 1, 0, T - 1)], x[np.clip(i0 + 2, 0, T - 1)]
    f2, f3 = f * f, f * f * f
    return 0.5 * ((2 * p1) + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f2 + (-p0 + 3 * p1 - 3 * p2 + p3) * f3)


# Nominal pose-servo gains of the vw_free wrists are read from the robot semantics (pose_servos).
def servo_gains_of(task):
    out = {}
    for side in task.hand_sides:
        s = task.robot.semantics["pose_servos"][f"{side}_wrist_joint"]
        out[side] = (float(s["kp_translation"]), float(s["kd_translation"]),
                     float(s["kp_rotation"]), float(s["kd_rotation"]))
    return out


def build_plan(task_path, *, control_hz=CONTROL_HZ, ik_iters=30, smooth_window_s=0.06, feedforward=True,
               grasp_part=None, squeeze_m=0.006, contact_m=0.012, tip_weight=1.0, grasp_mode="pregrasp",
               open_m=0.012, approach_frames=8, close_frames=6, z_margin_m=0.004, hand_sync=True,
               full_ik=False, w_pos=30.0, w_rot=0.3, wrist_smooth_s=0.1, merge_gap=12):
    import h2r_io
    task = h2r_io.load_task(task_path)
    ref, ref_time = load_reference(task)
    grasp_report = None
    if grasp_part and grasp_mode == "pregrasp":
        grasp_report = pregrasp_targets(task, ref, grasp_part, contact_m=contact_m, squeeze_m=squeeze_m,
                                        open_m=open_m, approach_frames=approach_frames,
                                        close_frames=close_frames, z_margin_m=z_margin_m, hand_sync=hand_sync,
                                        merge_gap=merge_gap)
    elif grasp_part:
        grasp_targets(task, ref, grasp_part, contact_m=contact_m, squeeze_m=squeeze_m)
    kin = Kinematics(task.robot.mjcf, list(task.hand_sides))
    n_ref = len(ref_time)
    dt = 1.0 / control_hz
    n_ctrl = int(round((n_ref - 1) / 30.0 * control_hz)) + 1
    t_ctrl = np.arange(n_ctrl) * dt
    plan = {"control_hz": np.float64(control_hz), "n_ref": np.int64(n_ref), "n_ctrl": np.int64(n_ctrl),
            "ref_hz": np.float64(30.0), "ref_time": ref_time,
            "hand_sides": np.array([str(s) for s in task.hand_sides], dtype="<U8")}
    for side in task.hand_sides:
        h = kin.hands[side]
        q = np.zeros(len(h["fingers"]))
        traj, costs = [], []
        wrist_traj = []
        pose = ref[side]["wrist_pose"][0].copy()
        for t in range(n_ref):
            target = ref[side].get("grasp_keypoints", ref[side]["keypoints"])[t]
            if full_ik:
                from retarget import solve_full
                start = ref[side]["wrist_pose"][t].copy()
                if t:
                    # warm start from the previous offset of the wrist from the human wrist
                    start[:3] += prev_offset
                pose, q, cost = solve_full(kin, side, target, start, q, wrist_ref=ref[side]["wrist_pose"][t],
                                           iters=ik_iters, w_pos=w_pos, w_rot=w_rot, tip_weight=tip_weight)
                prev_offset = pose[:3] - ref[side]["wrist_pose"][t][:3]
            else:
                pose = ref[side]["wrist_pose"][t]
                q, cost = kin.solve(side, target[1:], pose, q, iters=ik_iters, tip_weight=tip_weight)
            wrist_traj.append(np.array(pose, float).copy())
            traj.append(q.copy())
            costs.append(cost)
        fingers_ref = smooth_time_series(np.array(traj), 30.0, smooth_window_s)
        wrist_traj = np.array(wrist_traj)
        for t in range(1, n_ref):
            if wrist_traj[t, 3:] @ wrist_traj[t - 1, 3:] < 0:
                wrist_traj[t, 3:] *= -1
        if full_ik:
            wrist_traj[:, :3] = ref[side]["wrist_pose"][:, :3] + smooth_time_series(
                wrist_traj[:, :3] - ref[side]["wrist_pose"][:, :3], 30.0, wrist_smooth_s)
            sm = smooth_time_series(wrist_traj[:, 3:], 30.0, wrist_smooth_s)
            wrist_traj[:, 3:] = sm / np.linalg.norm(sm, axis=1, keepdims=True)
        ref[side]["wrist_plan"] = wrist_traj
        pos = catmull_rom(ref[side]["wrist_plan"][:, :3], ref_time, t_ctrl)
        quat = resample_quat(ref[side]["wrist_plan"][:, 3:], ref_time, t_ctrl)
        qf = np.clip(catmull_rom(fingers_ref, ref_time, t_ctrl), h["lo"][None], h["hi"][None])
        plan[f"{side}_wrist_pos"] = pos
        plan[f"{side}_wrist_quat"] = quat
        plan[f"{side}_fingers"] = qf
        plan[f"{side}_finger_lo"] = h["lo"]
        plan[f"{side}_finger_hi"] = h["hi"]
        plan[f"{side}_finger_names"] = np.array([str(n) for n in h["fingers"]], dtype="<U32")
        plan[f"ik_cost_m_{side}"] = np.float64(np.mean(costs))
    if grasp_report is not None:
        import json
        plan["grasp_report"] = np.array(json.dumps(grasp_report))
    if feedforward:
        plan = add_feedforward(plan, task.robot.mjcf, servo_gains_of(task))
    return plan


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    plan = build_plan(a.task)
    task_sides = [str(s) for s in plan["hand_sides"]]
    np.savez_compressed(a.output, **plan)
    print(json.dumps({"n_ctrl": int(plan["n_ctrl"]),
                      "ik_cost_m": {s: float(plan[f"ik_cost_m_{s}"]) for s in task_sides}}, indent=1))


def quat_log_body(q0, q1):
    """Body-frame rotation vector taking q0 to q1: Log(q0^-1 q1)."""
    from retarget import quat_mul, quat_conj, quat_rotvec
    return quat_rotvec(quat_mul(quat_conj(q0), q1))


def add_feedforward(plan, robot_xml, servo_gains, finger_lead_s=0.0, wrist_smooth_s=0.0):
    """Inverse-dynamics servo targets so the free wrists and the fingers follow the plan without lag.

    The bench drives a wrist with F = kp_t (p* - p) - kd_t v (world force) and tau = kp_r Log(q^-1 q*) - kd_r w
    (body torque), and a finger with tau = kp (u - q) - kv qdot.  With the plan's position, velocity and
    acceleration, mj_inverse on the robot model gives the generalized force each joint needs; solving the
    servo laws for the target gives p*, q* and u.
    """
    import mujoco
    from retarget import quat_mul, rotvec_quat
    model = mujoco.MjModel.from_xml_path(str(robot_xml))
    data = mujoco.MjData(model)
    hz = float(plan["control_hz"])
    dt = 1.0 / hz
    n = int(plan["n_ctrl"])
    sides = [str(s) for s in plan["hand_sides"]]
    qpos = np.tile(model.qpos0, (n, 1))
    qvel = np.zeros((n, model.nv))
    qacc = np.zeros((n, model.nv))
    info = {}
    for side in sides:
        jid = model.joint(f"{side}_wrist_joint").id
        qa, da = int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])
        pos, quat = plan[f"{side}_wrist_pos"], plan[f"{side}_wrist_quat"]
        names = [str(x) for x in plan[f"{side}_finger_names"]]
        fq = np.array([int(model.jnt_qposadr[model.joint(x).id]) for x in names])
        fd = np.array([int(model.jnt_dofadr[model.joint(x).id]) for x in names])
        qpos[:, qa:qa + 3] = pos
        qpos[:, qa + 3:qa + 7] = quat
        qpos[:, fq] = plan[f"{side}_fingers"]
        v = np.gradient(pos, dt, axis=0)
        w = np.zeros((n, 3))
        for i in range(n):
            a, b = max(i - 1, 0), min(i + 1, n - 1)
            w[i] = quat_log_body(quat[a], quat[b]) / ((b - a) * dt)
        qvel[:, da:da + 3] = v
        qvel[:, da + 3:da + 6] = w
        qvel[:, fd] = np.gradient(plan[f"{side}_fingers"], dt, axis=0)
        qacc[:, da:da + 6] = np.gradient(qvel[:, da:da + 6], dt, axis=0)
        qacc[:, fd] = np.gradient(qvel[:, fd], dt, axis=0)
        acts = np.array([model.actuator(f"{x}_ctrl").id for x in names])
        info[side] = (qa, da, fq, fd, acts)
    for side in sides:
        plan[f"{side}_wrist_target"] = np.zeros((n, 7))
        plan[f"{side}_finger_target"] = np.zeros((n, len(plan[f"{side}_finger_names"])))
    for i in range(n):
        data.qpos[:] = qpos[i]
        data.qvel[:] = qvel[i]
        data.qacc[:] = qacc[i]
        mujoco.mj_inverse(model, data)
        f = data.qfrc_inverse
        for side in sides:
            qa, da, fq, fd, acts = info[side]
            kp_t, kd_t, kp_r, kd_r = servo_gains[side]
            force = f[da:da + 3] + kd_t * qvel[i, da:da + 3]
            torque = f[da + 3:da + 6] + kd_r * qvel[i, da + 3:da + 6]
            p_t = qpos[i, qa:qa + 3] + force / kp_t
            q_t = quat_mul(qpos[i, qa + 3:qa + 7], rotvec_quat(torque / kp_r))
            plan[f"{side}_wrist_target"][i] = np.r_[p_t, q_t / np.linalg.norm(q_t)]
            # Finger joints: plain position targets.  Their inverse dynamics is dominated by the hand's
            # coupling constraints and contact, so a model feedforward there is not reliable.
            plan[f"{side}_finger_target"][i] = qpos[i, fq]
    return plan


# --------------------------------------------------------------------------------------------------------------
# Object-aware grasp targets: contacting fingertips are pulled onto (and slightly into) the object surface.
# --------------------------------------------------------------------------------------------------------------
TIP_SLOTS = (4, 8, 12, 16, 20)   # fingertip rows in the 21-keypoint layout (thumb..pinky)


def object_box(task, part):
    """Half extents and centre (part frame) of a part's visual mesh bounding box."""
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    geom = model.geom(task.object_binding["surface_geoms"][part][0])
    mid = int(geom.dataid[0])
    v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]].astype(float)
    R = quat_to_mat(geom.quat)
    v = v @ R.T + geom.pos
    lo, hi = v.min(0), v.max(0)
    return 0.5 * (hi - lo), 0.5 * (hi + lo)


def grasp_targets(task, ref, part, *, contact_m=0.012, squeeze_m=0.006, hold_pad_s=0.0):
    """Replace the fingertip targets of contacting fingers with points pressed into the object's box face.

    Contact is read from the human reference: a fingertip whose MANO tip lies within `contact_m` of the
    object's box.  Its target becomes its projection on the nearest face, moved `squeeze_m` inside.
    """
    pos, quat = task.demo.part_pose(part)
    half, centre = object_box(task, part)
    contact = {}
    for side in task.hand_sides:
        kp = ref[side]["keypoints"].copy()
        T = len(kp)
        flags = np.zeros((T, 5), bool)
        for t in range(T):
            R = quat_to_mat(quat[t])
            for j, row in enumerate(TIP_SLOTS):
                local = R.T @ (kp[t, row] - pos[t]) - centre
                outside = np.maximum(np.abs(local) - half, 0.0)
                dist = np.linalg.norm(outside)
                if dist > contact_m:
                    continue
                flags[t, j] = True
                # nearest face: the axis with the smallest gap to the face (largest |local|/half)
                axis = int(np.argmax(np.abs(local) / half))
                target = np.clip(local, -half, half)
                target[axis] = np.sign(local[axis]) * (half[axis] - squeeze_m)
                kp[t, row] = R @ (target + centre) + pos[t]
        ref[side]["grasp_keypoints"] = kp
        contact[side] = flags
    return contact


def _windows(flags, min_len=5, gap=4):
    """Contact windows [start, stop) of a boolean series, merging short gaps and dropping short blips."""
    f = flags.copy()
    idx = np.flatnonzero(f)
    if not len(idx):
        return []
    runs, s, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > gap:
            runs.append((s, prev + 1))
            s = i
        prev = i
    runs.append((s, prev + 1))
    return [(a, b) for a, b in runs if b - a >= min_len]


def pregrasp_targets(task, ref, part, *, contact_m=0.012, squeeze_m=0.006, open_m=0.012, approach_frames=8,
                     close_frames=6, z_margin_m=0.004, min_window=5, merge_gap=12, hand_sync=True):
    """Fingertip targets with an explicit approach-close-hold-open sequence on the object's box faces.

    For each contacting finger (read from the human reference) the face it touches is fixed over its contact
    window.  Before the window the fingertip goes to a point `open_m` outside that face, then closes over
    `close_frames` to `squeeze_m` inside it, holds, and opens again at the end of the window.  The tangential
    coordinates follow the human fingertip, kept `z_margin_m` inside the face edges so the finger does not
    land on a neighbouring face.
    """
    pos, quat = task.demo.part_pose(part)
    half, centre = object_box(task, part)
    T = len(pos)
    Rs = np.array([quat_to_mat(q) for q in quat])
    report = {}
    for side in task.hand_sides:
        kp = ref[side]["keypoints"].copy()
        report[side] = {}
        plans = []
        for j, row in enumerate(TIP_SLOTS):
            local = np.einsum("tji,tj->ti", Rs, kp[:, row] - pos) - centre
            gap = np.linalg.norm(np.maximum(np.abs(local) - half, 0.0), axis=1)
            flags = gap <= contact_m
            for start, stop in _windows(flags, min_len=min_window, gap=merge_gap):
                ratio = np.abs(local[start:stop]) / half
                axes = np.argmax(ratio, axis=1)
                axis = int(np.bincount(axes, minlength=3).argmax())
                sign = float(np.sign(np.median(local[start:stop, axis])) or 1.0)
                normal_world = Rs[start][:, axis] * sign
                if normal_world[2] < -0.7:
                    continue          # the face resting on the support cannot be reached
                plans.append([j, row, start, stop, axis, sign, local])
        if plans and hand_sync:
            # one closing time per hand: every finger of the main hold closes with the earliest one
            long_ = [p for p in plans if p[3] - p[2] >= 20]
            if long_:
                onset = min(p[2] for p in long_)
                for p in long_:
                    p[2] = onset
        for j, row, start, stop, axis, sign, local in plans:
            if True:
                a0 = max(start - approach_frames, 0)
                a1 = min(stop + approach_frames, T)
                for t in range(a0, a1):
                    if t < start:
                        depth = half[axis] + open_m
                    elif t < start + close_frames:
                        u = (t - start + 1) / close_frames
                        depth = (1 - u) * (half[axis] + open_m) + u * (half[axis] - squeeze_m)
                    elif t < stop - close_frames:
                        depth = half[axis] - squeeze_m
                    elif t < stop:
                        u = (stop - t) / close_frames
                        depth = (1 - u) * (half[axis] + open_m) + u * (half[axis] - squeeze_m)
                    else:
                        depth = half[axis] + open_m
                    target = np.clip(local[t], -half + z_margin_m, half - z_margin_m)
                    target[axis] = sign * depth
                    w = 1.0
                    if t >= stop:
                        # blend back to the human fingertip after the release
                        w = max(0.0, 1.0 - (t - stop) / approach_frames)
                    if t < start:
                        w = min(1.0, (t - a0 + 1) / max(start - a0, 1))
                    new = Rs[t] @ (target + centre) + pos[t]
                    kp[t, row] = w * new + (1 - w) * kp[t, row]
                report[side].setdefault(j, []).append((int(start), int(stop), axis, sign))
        ref[side]["grasp_keypoints"] = kp
    return report
