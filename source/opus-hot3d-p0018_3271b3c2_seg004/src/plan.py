"""Grasp-aware plan: IK-retargeted hand trajectory plus object-contact squeeze and lead compensation.

plan(task) -> dict with per-hand wrist poses (T,7) and finger joints (T,22) on the 30 Hz reference clock.
"""
import numpy as np
import mujoco

from ik import retarget, HandIK, human_keypoints, MANO_KEYPOINT_INDICES

SQUEEZE = {"thumb": [(2, 1.0), (4, 0.5)], "index": [(5, 1.0), (7, 0.5)], "middle": [(9, 1.0), (11, 0.5)],
           "ring": [(13, 1.0), (15, 0.5)], "pinky": [(18, 1.0), (20, 0.5)]}
# Finger flexion joints (indices into the 22 finger joints) and their closing direction (+1 = flex).
FLEX = {"thumb": [0, 2, 4], "index": [5, 7, 8], "middle": [9, 11, 12], "ring": [13, 15, 16],
        "pinky": [18, 20, 21]}


def object_surface_points(task, n=1500):
    import trimesh
    mesh = trimesh.load(str(task.demo.path) + "/meshes/target_visual.obj", force="mesh")
    pts, _ = trimesh.sample.sample_surface_even(mesh, n, seed=0)
    return np.asarray(pts)


def quat_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def contact_profile(task, side, P, radius=0.03, smooth=5):
    """Per frame and finger, a 0..1 weight that the human fingertip is near the object surface."""
    pos, quat = task.demo.part_pose("target")
    H = np.asarray(task.demo.hands[side].joints_m)[:, MANO_KEYPOINT_INDICES]
    tips = H[:, [4, 8, 12, 16, 20]]
    T = len(H)
    dist = np.zeros((T, 5))
    for t in range(T):
        W = P @ quat_mat(quat[t]).T + pos[t]
        dist[t] = np.linalg.norm(tips[t][:, None] - W[None], axis=2).min(1)
    w = np.clip((radius + 0.02 - dist) / 0.02, 0, 1)
    # smooth in time
    k = np.ones(smooth) / smooth
    w = np.stack([np.convolve(np.pad(w[:, i], (smooth // 2, smooth // 2), mode="edge"), k, mode="valid")
                  for i in range(5)], 1)[:T]
    return w, dist


def smooth_series(x, k=5):
    """Centered moving average along axis 0 with edge padding."""
    if k <= 1:
        return x.copy()
    pad = k // 2
    xp = np.pad(x, [(pad, pad)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    ker = np.ones(k) / k
    return np.stack([np.convolve(xp[:, i], ker, mode="valid") for i in range(x.shape[1])], 1)


def quat_mul(a, b):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_log(q):
    """Axis-angle vector of a unit quaternion (shortest arc)."""
    q = q if q[0] >= 0 else -q
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def quat_exp(v):
    q = np.zeros(4)
    ang = np.linalg.norm(v)
    if ang < 1e-12:
        return np.array([1.0, 0, 0, 0])
    mujoco.mju_axisAngle2Quat(q, v / ang, ang)
    return q


def wrist_feedforward(W, dt, servo, mass, inertia, smooth=5, acc_gain=1.0):
    """Pose-servo inversion: command = ref + (kd*v + M*a)/kp (translation) and the body-frame analogue
    for rotation, so that the spring-damper servo with absolute-velocity damping tracks the reference."""
    T = len(W)
    P = smooth_series(W[:, :3], smooth)
    V = np.gradient(P, dt, axis=0)
    A = np.gradient(smooth_series(V, smooth), dt, axis=0)
    cmd = W.copy()
    cmd[:, :3] = W[:, :3] + (servo["kd_translation"] * V + acc_gain * mass * A) / servo["kp_translation"]
    # body-frame angular velocity from consecutive quaternions
    Q = W[:, 3:]
    om = np.zeros((T, 3))
    for t in range(T - 1):
        om[t] = quat_log(quat_mul(quat_conj(Q[t]), Q[t + 1])) / dt
    om[-1] = om[-2]
    om = smooth_series(np.concatenate([om[:1], 0.5 * (om[1:] + om[:-1])]), smooth)
    al = np.gradient(om, dt, axis=0)
    al = smooth_series(al, smooth)
    for t in range(T):
        tau = servo["kd_rotation"] * om[t] + acc_gain * inertia * al[t]
        cmd[t, 3:] = quat_mul(Q[t], quat_exp(tau / servo["kp_rotation"]))
    return cmd


def retarget_all(task, model):
    """Keypoint IK for every participating hand (the expensive, parameter-free stage)."""
    raw = {}
    for side in task.hand_sides:
        W, F, E = retarget(model, task.robot.semantics, task.demo, side)
        raw[side] = {"wrist": W, "fingers": F, "ik_err": E}
    return raw


def build_plan(task, model, raw=None, squeeze=0.25, radius=0.03, ff_smooth=5, acc_gain=1.0):
    """Final plan: IK result + contact-weighted finger squeeze + pose-servo feedforward."""
    sem = task.robot.semantics
    raw = raw or retarget_all(task, model)
    P = object_surface_points(task)
    plan = {}
    for side in task.hand_sides:
        W, F, E = raw[side]["wrist"], raw[side]["fingers"], raw[side]["ik_err"]
        if "contact" in raw[side]:
            w, dist = raw[side]["contact"], np.nan_to_num(raw[side]["robot_dist"], nan=1.0)
            gate = np.clip((0.006 - dist) / 0.004, 0, 1)   # planned finger at / inside the surface
            sw = smooth_series(w * gate, 5)
        else:
            w, dist = contact_profile(task, side, P, radius=radius)
            sw = w
        Fs = F.copy()
        ik = HandIK(model, sem, side)
        for i, name in enumerate(SQUEEZE):
            for j, k in SQUEEZE[name]:
                Fs[:, j] = F[:, j] + squeeze * k * sw[:, i]
        Fs = np.clip(Fs, ik.lo, ik.hi)
        servo = sem["pose_servos"][sem["hands"][side]["arm"]["joints"][0]]
        body = model.body(servo["body"]).id
        mass = float(model.body_subtreemass[body])
        inertia = float(model.body_inertia[body].mean()) + 0.007
        dt = float(np.mean(np.diff(task.demo.time_s)))
        Wc = wrist_feedforward(W, dt, servo, mass, inertia, smooth=ff_smooth, acc_gain=acc_gain)
        w30, _ = contact_profile(task, side, P, radius=0.03)
        plan[side] = {"contact30": w30, "wrist": W, "wrist_cmd": Wc, "fingers": F, "fingers_squeeze": Fs, "contact": w,
                      "tip_dist": dist, "ik_err": E}
    plan["time_s"] = np.asarray(task.demo.time_s)
    return plan


def onset_contact(task, side, P, radius):
    """Contact weights with gap filling (radius) only after each finger's first firm contact (3 cm)."""
    w, dist = contact_profile(task, side, P, radius=radius)
    w0, _ = contact_profile(task, side, P, radius=0.03)
    for f in range(w.shape[1]):
        on = np.where(w0[:, f] > 0.5)[0]
        first = on[0] if len(on) else len(w)
        w[:first, f] = w0[:first, f]
    return w, dist


def retarget_grasp(task, model, iters=40, d_target=-0.002, w_contact=3.0, radius=0.03, sides=None, r_in=(0.125, 0.142),
                   r_top=None, d_solo=None, log=print):
    """Grasp-aware retargeting: keypoint IK to rim-pinch-adjusted targets, then contact refinement."""
    from contact_ik import ContactIK
    from grasp import RimProfile, grasp_targets
    import time
    sem = task.robot.semantics
    pos, quat = task.demo.part_pose("target")
    prof = RimProfile(str(task.demo.path) + "/meshes/target_visual.obj")
    P = object_surface_points(task)
    raw = {}
    for side in (sides or task.hand_sides):
        t0 = time.time()
        H = human_keypoints(task.demo, side)
        w, _ = onset_contact(task, side, P, radius)
        others = [o for o in task.hand_sides if o != side]
        other_w = np.max([contact_profile(task, o, P, radius=0.03)[0].mean(1) for o in others], 0) if others else np.zeros(len(w))
        Hn = grasp_targets(H, pos, quat, w, prof, r_in=r_in, r_top=r_top)
        ik = ContactIK(model, sem, side)
        T = len(H)
        W, F, E = np.zeros((T, 7)), np.zeros((T, 22)), np.zeros((T, 21))
        from ik import initial_wrist
        qw, qf = initial_wrist(task.demo, side, 0), np.clip(np.full(22, 0.2), ik.lo, ik.hi)
        tipw = np.ones(21)
        tipw[[4, 8, 12, 16, 20]] = 2.0
        for t in range(T):
            qw, qf, _ = ik.solve(Hn[t], qw, qf, iters=300 if t == 0 else 60, weights=tipw,
                                 q_prev=None if t == 0 else F[t - 1], smooth=1e-3)
            op = np.concatenate([pos[t], quat[t]])
            dt_t = d_target if (d_solo is None or other_w[t] > 0.5) else d_solo
            qw, qf = ik.refine(Hn[t], op, qw, qf, w[t], iters=iters, d_target=dt_t, w_contact=w_contact,
                               kp_weights=tipw)
            W[t], F[t] = qw, qf
            E[t] = np.linalg.norm(ik.keypoints(qw, qf) - H[t], axis=1)
        log(f"{side}: grasp retarget {time.time() - t0:.0f}s, kp err max {E.mean(1).max():.3f}, "
            f"tip err max {E[:, [4, 8, 12, 16, 20]].mean(1).max():.3f}")
        dist = np.array([ik.report(np.concatenate([pos[t], quat[t]]), W[t], F[t]) for t in range(T)])
        raw[side] = {"wrist": W, "fingers": F, "ik_err": E, "targets": Hn, "contact": w, "robot_dist": dist}
    return raw
