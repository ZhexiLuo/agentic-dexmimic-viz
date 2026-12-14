"""Reference plan: keypoint IK per frame, temporal smoothing, servo feedforward and grasp closure."""
import numpy as np
import mujoco
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

import kpik


def _smooth(x, sigma):
    return gaussian_filter1d(x, sigma, axis=0, mode="nearest") if sigma > 0 else x


class HandPlan:
    """Wrist pose, its velocity / acceleration (body frame for rotation) and finger joints on the 30 Hz grid."""

    def __init__(self, time_s, ik, servo, sigma=1.0, finger_sigma=0.7, q_cmd=None):
        self.t = np.asarray(time_s, float)
        dt = np.diff(self.t).mean()
        pos = _smooth(ik["wrist_pos"], sigma)
        rot = Rotation.from_quat(ik["wrist_quat"][:, [1, 2, 3, 0]])
        # Smooth rotations through a continuous rotation-vector chart around the first frame.
        rv = (rot[0].inv() * rot).as_rotvec()
        rot = rot[0] * Rotation.from_rotvec(_smooth(rv, sigma))
        self.pos, self.rot = pos, rot
        self.vel = np.gradient(pos, dt, axis=0)
        self.acc = np.gradient(self.vel, dt, axis=0)
        # Body-frame angular velocity: R_i^T R_{i+1} = exp(w dt).
        w = np.zeros((len(self.t), 3))
        w[:-1] = (rot[:-1].inv() * rot[1:]).as_rotvec() / dt
        w[-1] = w[-2]
        w = np.vstack([w[:1], 0.5 * (w[1:] + w[:-1])])
        self.w = w
        self.alpha = np.gradient(w, dt, axis=0)
        self.q = _smooth(ik["q"], finger_sigma)
        self.q_cmd = self.q if q_cmd is None else _smooth(q_cmd, finger_sigma)
        self.slerp = Slerp(self.t, rot)
        self.servo = servo
        self.mass = servo["kd_translation"] ** 2 / (4 * servo["kp_translation"])
        self.inertia = servo["kd_rotation"] ** 2 / (4 * servo["kp_rotation"])

    def _interp(self, arr, t):
        return np.array([np.interp(t, self.t, c) for c in arr.reshape(len(arr), -1).T]).reshape(arr.shape[1:])

    def reference(self, t):
        t = float(np.clip(t, self.t[0], self.t[-1]))
        return self._interp(self.pos, t), self.slerp([t])[0], self._interp(self.q, t)

    def command(self, t, feedforward=1.0):
        """Pose target [x y z qw qx qy qz] that makes the spring-damper servo follow the reference."""
        t = float(np.clip(t, self.t[0], self.t[-1]))
        p, R, _ = self.reference(t)
        q = self._interp(self.q_cmd, t)
        v, a = self._interp(self.vel, t), self._interp(self.acc, t)
        w, al = self._interp(self.w, t), self._interp(self.alpha, t)
        s = self.servo
        p_cmd = p + feedforward * (self.mass * a + s["kd_translation"] * v) / s["kp_translation"]
        R_cmd = R * Rotation.from_rotvec(feedforward * (self.inertia * al + s["kd_rotation"] * w) / s["kp_rotation"])
        x, y, z, wq = R_cmd.as_quat()
        return np.concatenate([p_cmd, [wq, x, y, z]]), q


def build(task, iters=80):
    """Run IK on both participating hands; returns {side: ik dict}."""
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    sem = task.robot.semantics
    return model, {s: kpik.retarget(model, task.demo, s, sem["hands"][s]["fingers"]["joints"], iters=iters)
                   for s in task.hand_sides}


FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# Keypoint indices (in the 21-point layout) of each finger's last two points (DIP/IP and tip).
FINGER_POINTS = {f: (4 * k + 3, 4 * k + 4) for k, f in enumerate(FINGERS)}


def contact_geometry(task, model, ik, side):
    """Per frame and finger: distance (m), unit direction (finger -> object) and index of the nearest object.

    The hand is placed at the IK solution and each object at its reference pose.
    Returns dist [T,5], dirs [T,5,3], obj [T,5] (index into task.demo.objects order).
    """
    d = mujoco.MjData(model)
    sem = task.robot.semantics
    names = list(task.demo.objects)
    ogeoms = []
    for k, o in enumerate(names):
        b = model.body(task.demo.objects[o].root_body).id
        ogeoms += [(k, g) for g in range(model.ngeom) if model.geom_bodyid[g] == b and model.geom_contype[g]]
    fgeoms = {f: [model.geom(f"{side}_{f}_DP").id, model.geom(f"{side}_{f}_elastomer").id] for f in FINGERS}
    T = len(task.demo.time_s)
    dist = np.full((T, 5), 1.0)
    dirs = np.zeros((T, 5, 3))
    obj = np.zeros((T, 5), int)
    fromto = np.zeros(6)
    wj = model.joint(f"{side}_wrist_joint").qposadr[0]
    fq = [model.joint(n).qposadr[0] for n in sem["hands"][side]["fingers"]["joints"]]
    for i in range(T):
        d.qpos[wj:wj + 3] = ik[side]["wrist_pos"][i]
        d.qpos[wj + 3:wj + 7] = ik[side]["wrist_quat"][i]
        d.qpos[fq] = ik[side]["q"][i]
        for o in names:
            ob = task.demo.objects[o]
            pos, quat = task.demo.part_pose(ob.root_part)
            a = model.joint(ob.root_joint).qposadr[0]
            d.qpos[a:a + 3], d.qpos[a + 3:a + 7] = pos[i], quat[i]
        mujoco.mj_kinematics(model, d)
        for k, f in enumerate(FINGERS):
            for fg in fgeoms[f]:
                for oi, og in ogeoms:
                    dd = mujoco.mj_geomDistance(model, d, fg, og, 0.05, fromto)
                    if dd < dist[i, k]:
                        v = fromto[3:] - fromto[:3]
                        nv = np.linalg.norm(v)
                        if nv > 1e-9:
                            dist[i, k], obj[i, k] = dd, oi
                            dirs[i, k] = v / nv * (1.0 if dd >= 0 else -1.0)
    return dist, dirs, obj


def lifted_mask(task, rise=0.01, pad=6):
    """[T, n_objects]: object raised more than `rise` above its initial height (dilated by `pad` frames)."""
    out = []
    for o in task.demo.objects.values():
        pos, _ = task.demo.part_pose(o.root_part)
        up = pos[:, 2] - pos[0, 2] > rise
        out.append(np.array([up[max(0, i - pad):i + pad + 1].any() for i in range(len(up))]))
    return np.stack(out, 1)


def _runs(mask):
    out, i = [], 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j < len(mask) and mask[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def grasp_intervals(task, dist, obj, side, contact_dist=0.006, min_fingers=2, min_len=6, gap=3, exclude=""):
    """[T, n_objects] mask of frames in which this hand grasps each object in the reference.

    A grasp frame has >= min_fingers fingers within contact_dist of a lifted object; gaps <= `gap` frames are
    merged and runs shorter than `min_len` frames dropped.
    """
    names = list(task.demo.objects)
    lifted = lifted_mask(task)
    T = len(dist)
    out = np.zeros((T, len(names)), bool)
    for o, name in enumerate(names):
        if f"{side}:{name}" in exclude.split(","):
            continue
        raw = ((dist < contact_dist) & (obj == o)).sum(1) >= min_fingers
        runs = _runs(raw)
        merged = []
        for a, b in runs:
            if merged and a - merged[-1][1] <= gap:
                merged[-1] = (merged[-1][0], b)
            else:
                merged.append((a, b))
        for a, b in merged:
            if b - a >= min_len and lifted[a:b, o].any():
                out[a:b, o] = True
    return out


def closure_q(task, model, ik, side, depth=0.01, contact_dist=0.006, min_run=6, lead=2, hold=2, min_fingers=2,
              clearance=0.006, reach=0.03, geom=None, exclude="", wrap=True, surface_rel=False):
    """Finger commands for a stable grasp.

    During a reference grasp of an object, every finger whose distal segment is within `reach` of that object is
    pushed `depth` past its surface (the position servos then squeeze). Outside grasps, fingers that touch an
    object are moved out to `clearance`.
    """
    dist, dirs, obj = geom if geom is not None else contact_geometry(task, model, ik, side)
    T = len(dist)
    grasp_obj = grasp_intervals(task, dist, obj, side, contact_dist, min_fingers=min_fingers, min_len=min_run, exclude=exclude)
    gmask = np.zeros((T, 5))
    for o in range(grasp_obj.shape[1]):
        g = grasp_obj[:, o].copy()
        for a, b in _runs(g):
            g[max(0, a - lead):min(T, b + hold)] = True
        for k in range(5):
            sel = g & (obj[:, k] == o) & (dist[:, k] < (reach if wrap else contact_dist))
            gmask[sel, k] = 1.0
    act = gaussian_filter1d(gmask, 1.0, axis=0, mode="nearest")
    clear = (dist < clearance) & (gmask == 0)
    hik = kpik.HandIK(model, side, task.robot.semantics["hands"][side]["fingers"]["joints"])
    q_out = ik[side]["q"].copy()
    for i in range(T):
        if act[i].max() < 1e-3 and not clear[i].any():
            continue
        hik.set(ik[side]["wrist_pos"][i], ik[side]["wrist_quat"][i], ik[side]["q"][i])
        pts = hik.points()
        tg = pts.copy()
        w = np.ones(21) * 0.05
        w[0] = 0
        for k, f in enumerate(FINGERS):
            dk = float(np.clip(dist[i, k], -0.02, reach))
            if act[i, k] >= 1e-3:
                push = (depth + (dk if surface_rel else max(dk, 0.0))) * act[i, k]
            elif clear[i, k]:
                push = dk - clearance  # negative: move away from the object
            else:
                continue
            for p in FINGER_POINTS[f]:
                tg[p] = pts[p] + push * dirs[i, k]
                w[p] = 1.0
        q_out[i] = kpik.finger_ik(hik, ik[side]["wrist_pos"][i], ik[side]["wrist_quat"][i], ik[side]["q"][i], tg, w)
    return q_out, act


class Controller:
    """Open-loop retargeted plan plus object-pose feedback on the wrist of the hand that grasps each object.

    While hand `s` grasps object `o` (weight w in [0, 1]), its wrist target is rotated about the observed object
    centre by the clipped rotation error of the object and shifted by its clipped position error, so that the held
    object is driven back toward its reference pose.
    """

    def __init__(self, task, model, ik, depth=0.01, contact_dist=0.006, min_fingers=3, clearance=0.015,
                 reach=0.03, lead=2, exclude="", k_pos=0.0, k_rot=0.0, max_pos=0.02, max_rot_deg=15.0,
                 fb_lead=0, fb_hold=0, fb_sides="left,right", surface_rel=False):
        sem = task.robot.semantics
        self.task, self.sem = task, sem
        servos = sem["pose_servos"]
        self.objects = list(task.demo.objects)
        T = len(task.demo.time_s)
        self.hands, self.weights = {}, {}
        for s in task.hand_sides:
            geom = contact_geometry(task, model, ik, s)
            q_cmd, _ = closure_q(task, model, ik, s, depth=depth, contact_dist=contact_dist, min_fingers=min_fingers,
                                 clearance=clearance, reach=reach, lead=lead, exclude=exclude, geom=geom,
                                 surface_rel=surface_rel)
            arm = sem["hands"][s]["arm"]["joints"][0]
            self.hands[s] = HandPlan(task.demo.time_s, ik[s], servos[arm], q_cmd=q_cmd)
            g = grasp_intervals(task, geom[0], geom[2], s, contact_dist, min_fingers=min_fingers, exclude=exclude)
            w = np.zeros(g.shape)
            for o in range(g.shape[1]):
                for a, b in _runs(g[:, o]):
                    w[max(0, a - fb_lead):min(T, b + fb_hold), o] = 1.0
            self.weights[s] = gaussian_filter1d(w, 1.5, axis=0, mode="nearest")
        self.ref = {}
        for name, o in task.demo.objects.items():
            pos, quat = task.demo.part_pose(o.root_part)
            self.ref[name] = (np.asarray(pos), Slerp(task.demo.time_s, Rotation.from_quat(np.asarray(quat)[:, [1, 2, 3, 0]])))
        self.t = np.asarray(task.demo.time_s)
        self.k_pos, self.k_rot, self.max_pos, self.max_rot = k_pos, k_rot, max_pos, np.radians(max_rot_deg)
        self.root_bodies = {name: o.root_body for name, o in task.demo.objects.items()}
        self.fb_sides = fb_sides.split(",")

    def object_reference(self, name, t):
        t = float(np.clip(t, self.t[0], self.t[-1]))
        pos, slerp = self.ref[name]
        return np.array([np.interp(t, self.t, c) for c in pos.T]), slerp([t])[0]

    def initial(self):
        out = {}
        for s, hp in self.hands.items():
            p, R, q = hp.reference(0.0)
            x, y, z, w = R.as_quat()
            out[s] = (np.concatenate([p, [w, x, y, z]]), q)
        return out

    def targets(self, t, observed=None):
        """{side: (pose [7], finger q)} at time t; observed maps object name -> (pos [3], quat wxyz [4])."""
        out = {}
        ti = float(np.clip(t, self.t[0], self.t[-1]))
        for s, hp in self.hands.items():
            pose, q = hp.command(t)
            if observed and (self.k_pos > 0 or self.k_rot > 0) and s in self.fb_sides:
                w = np.array([np.interp(ti, self.t, self.weights[s][:, o]) for o in range(len(self.objects))])
                o = int(np.argmax(w))
                if w[o] > 1e-3 and self.objects[o] in observed:
                    name = self.objects[o]
                    p_ref, R_ref = self.object_reference(name, t)
                    p_act, q_act = observed[name]
                    R_act = Rotation.from_quat(np.asarray(q_act)[[1, 2, 3, 0]])
                    dp = self.k_pos * w[o] * (p_ref - p_act)
                    n = np.linalg.norm(dp)
                    if n > self.max_pos:
                        dp *= self.max_pos / n
                    rv = self.k_rot * w[o] * (R_ref * R_act.inv()).as_rotvec()
                    n = np.linalg.norm(rv)
                    if n > self.max_rot:
                        rv *= self.max_rot / n
                    dR = Rotation.from_rotvec(rv)
                    R_w = Rotation.from_quat(np.asarray(pose[3:])[[1, 2, 3, 0]])
                    p_w = np.asarray(p_act) + dR.apply(pose[:3] - np.asarray(p_act)) + dp
                    x, y, z, ww = (dR * R_w).as_quat()
                    pose = np.concatenate([p_w, [ww, x, y, z]])
            out[s] = (pose, q)
        return out
