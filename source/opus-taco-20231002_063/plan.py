"""Offline planner: keypoint IK of both hands + hold schedule + grip bias, producing the Controller plan."""
import json
import numpy as np
import mujoco
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline
import retarget as R

FLEX = ("MCP_FE", "PIP", "DIP", "thumb_IP", "thumb_MCP_FE", "thumb_CMC_FE")


def smooth(x, sigma):
    if sigma <= 0:
        return np.asarray(x, float).copy()
    return gaussian_filter1d(np.asarray(x, float), sigma, axis=0, mode="nearest")


def smooth_quat(q, sigma):
    q = np.asarray(q, float).copy()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    q = smooth(q, sigma)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def contact_schedule(demo, side, part, near_m=0.03):
    """Per frame min distance between the human hand mesh vertices and the reference object origin-free test:
    we use the hand-joint-to-object-surface proxy given by the demo collision analysis if present, else joints."""
    return None


def solve_cached(m, demo, side, ik, cache):
    ik = dict(ik)
    key = json.dumps([side, ik], sort_keys=True)
    if cache is not None and key in cache:
        return cache[key]
    if ik.get("contact_weight", 0) > 0:
        ik["object_poses"] = {p: demo.part_pose(p) for p in demo.part_order}
    if "tip_weight" in ik:
        w = np.ones(21)
        w[[4, 8, 12, 16, 20]] = ik.pop("tip_weight")
        ik["weights"] = w
    out = R.solve_hand(m, demo, side, **ik)
    if cache is not None:
        cache[key] = out
    return out


def blend_phases(sols, ranges, T):
    """Weights per phase: 1 inside [start, end], linear ramps across the gaps between consecutive phases."""
    k = np.arange(T, dtype=float)
    W = []
    for i, (a, b) in enumerate(ranges):
        w = np.ones(T)
        if i > 0:
            pa = ranges[i - 1][1]
            w = np.where(k < a, np.clip((k - pa) / max(a - pa, 1), 0, 1), w)
        if i < len(ranges) - 1:
            nb = ranges[i + 1][0]
            w = np.where(k > b, np.clip((nb - k) / max(nb - b, 1), 0, 1), w)
        W.append(w)
    W = np.array(W)
    W /= W.sum(0, keepdims=True)
    pos = sum(W[i][:, None] * s[0] for i, s in enumerate(sols))
    ref = sols[0][1]
    quat = 0
    for i, s in enumerate(sols):
        q = s[1] * np.sign(np.sum(s[1] * ref, axis=1, keepdims=True))
        quat = quat + W[i][:, None] * q
    quat = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    fingers = sum(W[i][:, None] * s[2] for i, s in enumerate(sols))
    err = sum(W[i][:, None] * s[3] for i, s in enumerate(sols))
    return pos, quat, fingers, err, sols[0][4]


def build_plan(task, params):
    m = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    demo = task.demo
    t = np.asarray(demo.time_s, float)
    plan = {}
    for side in task.hand_sides:
        spec = params.get("ik", {}).get(side, {})
        if "phases" in spec:
            # Several IK solutions blended over time: [[ik options, start_frame, end_frame], ...]
            sols = [solve_cached(m, demo, side, ph[0], params.get("_cache")) for ph in spec["phases"]]
            pos, quat, fingers, err, names = blend_phases(sols, [ph[1:] for ph in spec["phases"]], len(t))
        else:
            pos, quat, fingers, err, names = solve_cached(m, demo, side, spec, params.get("_cache"))
        sig = params.get("smooth_sigma", 1.0)
        pos, quat, fingers = smooth(pos, sig), smooth_quat(quat, sig), smooth(fingers, sig)
        ffs = params.get("ff_sigma", 2.0)
        ff_pos, ff_quat = smooth(pos, ffs), smooth_quat(quat, ffs)
        hm = R.HandModel(m, side)
        carriage = m.body(f"{side}_wrist_carriage").id
        mass = float(m.body_subtreemass[carriage])
        inertia = m.body_inertia[carriage].copy() + m.body_inertia[hm.wrist_body]
        grasp = params.get("grasp", {}).get(side)
        if grasp:
            part = grasp["part"]
            pp, pq = demo.part_pose(part)
            b = m.body(f"object_{part}")
            obj_mass = float(m.body_mass[b.id])
            com_local = m.body_ipos[b.id].copy()
            # object COM in the wrist frame per reference frame
            com_w = np.array([R.quat_to_mat(pq[k]) @ com_local + pp[k] for k in range(len(t))])
            com_in_wrist = np.array([R.quat_to_mat(quat[k]).T @ (com_w[k] - pos[k]) for k in range(len(t))])
            t_on, t_off0, t_off1 = grasp["release_start_s"], grasp["release_start_s"], grasp["release_end_s"]
            hold = lambda tt, a=t_off0, b_=t_off1: float(1.0 - smoothstep((tt - a) / (b_ - a)))
            flex = np.array([any(n.endswith(k) for k in FLEX) for n in names], float)
            amount = np.array([grasp["grip_rad"] * (grasp.get("thumb_scale", 1.0) if "thumb" in n else 1.0)
                               for n in names]) * flex
            rise = grasp.get("rise_s", 0.0)
            thumb_rise = grasp.get("thumb_rise_s", 0.0)
            thumb_delay = grasp.get("thumb_delay_s", 0.0)
            is_thumb = np.array(["thumb" in n for n in names])
            open_amt = grasp.get("open_rad", 0.0) * flex
            open_end = grasp.get("open_end_s", t_off1 + 0.3)
            def grip(tt, amount=amount, hold=hold, rise=rise, open_amt=open_amt, a=t_off0, b_=t_off1, e=open_end):
                g = hold(tt) * (smoothstep(tt / rise) if rise > 0 else 1.0)
                if thumb_rise > 0:
                    g = g * np.where(is_thumb, smoothstep((tt - thumb_delay) / thumb_rise), 1.0)
                # active opening after release, fading back to the reference fingers by open_end_s
                o = smoothstep((tt - a) / max(b_ - a, 1e-3)) * (1.0 - smoothstep((tt - b_) / max(e - b_, 1e-3)))
                return amount * g - open_amt * o
            cw = lambda tt, c=com_in_wrist: np.array([np.interp(tt, t, c[:, i]) for i in range(3)])
            obj_body = f"object_{part}"
            ps = CubicSpline(t, pp, bc_type="clamped")
            rs = RotationSpline(t, Rotation.from_quat(np.concatenate([pq[:, 1:], pq[:, :1]], 1) *
                                                      np.sign(np.sum(pq * pq[:1], 1, keepdims=True))))
            obj_pos = lambda tt, ps=ps: ps(float(np.clip(tt, t[0], t[-1])))
            obj_rot = lambda tt, rs=rs: rs(float(np.clip(tt, t[0], t[-1])))
        else:
            obj_mass = 0.0
            hold = lambda tt: 0.0
            grip = lambda tt, n=len(names): np.zeros(n)
            cw = lambda tt: np.zeros(3)
            obj_body, obj_pos, obj_rot = None, None, None
        plan[side] = dict(t=t, pos=pos, ff_pos=ff_pos, ff_quat=ff_quat, quat=quat, fingers=fingers, finger_names=names, mass=mass,
                          inertia=inertia, hold=hold, grip=grip, object_mass=obj_mass, object_com_in_wrist=cw,
                          finger_lo=hm.lo, finger_hi=hm.hi, ik_error=err,
                          object_body=obj_body, obj_pos=obj_pos, obj_rot=obj_rot)
    return plan
