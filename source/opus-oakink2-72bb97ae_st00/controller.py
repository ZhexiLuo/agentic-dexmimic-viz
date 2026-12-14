"""Plan construction and per-tick target generation (keypoint IK plan + grasp-closure bias)."""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation, Slerp

from ik import retarget, MANO_KEYPOINT_INDICES, HandIK

FLEX_TOKENS = ("MCP_FE", "PIP", "DIP", "_IP", "CMC_FE")


def contact_window(demo, side, part, radius=0.05):
    """Per-frame 0/1: the reference hand holds the part (keypoints near the part origin)."""
    pos, _ = demo.part_pose(part)
    joints = np.asarray(demo.hands[side].joints_m)
    dist = np.linalg.norm(joints - pos[:, None], axis=-1).min(axis=1)
    return (dist < radius).astype(float)


def smooth_ramp(mask, dt, ramp_s):
    """A 0..1 envelope that rises/falls linearly over ramp_s around the mask."""
    n = max(1, int(round(ramp_s / dt)))
    kernel = np.ones(n) / n
    return np.clip(np.convolve(mask, kernel, mode="same"), 0, 1)


def motion_interval(time_s, pos, quat, pos_tol=0.005, rot_tol_deg=3.0):
    """First and last reference time at which the part has left its initial / final rest pose."""
    r0 = Rotation.from_quat(quat[0], scalar_first=True)
    r1 = Rotation.from_quat(quat[-1], scalar_first=True)
    rots = Rotation.from_quat(quat, scalar_first=True)
    moved0 = (np.linalg.norm(pos - pos[0], axis=1) > pos_tol) | (np.degrees((r0.inv() * rots).magnitude()) > rot_tol_deg)
    moved1 = (np.linalg.norm(pos - pos[-1], axis=1) > pos_tol) | (np.degrees((r1.inv() * rots).magnitude()) > rot_tol_deg)
    return time_s[np.argmax(moved0)], time_s[len(moved1) - 1 - np.argmax(moved1[::-1])]


def grasp_schedule(time_s, pos, quat, sq):
    """Radial weight per frame: -open_ratio (hand opened) during the approach, ramping to +1 (squeeze)
    just before the reference lift-off, held while carried, and ramping back to 0 after the put-down."""
    lift, place = motion_interval(time_s, pos, quat)
    t_close = lift - sq["close_before_s"]
    w = np.zeros(len(time_s))
    o0 = t_close - sq["open_s"]
    opening = (time_s >= o0 - 0.5) & (time_s < t_close)
    w[opening] = -sq["open_ratio"] * np.clip((time_s[opening] - (o0 - 0.5)) / 0.5, 0, 1)
    closing = (time_s >= t_close)
    ramp_in = np.clip((time_s - t_close) / sq["close_ramp_s"], 0, 1)
    ramp_out = np.clip(1 - (time_s - (place + sq["release_after_s"])) / sq["close_ramp_s"], 0, 1)
    w[closing] = (-sq["open_ratio"] * (1 - ramp_in) + ramp_in)[closing] * ramp_out[closing]
    return w


def clearance_spec(model, demo, side, params, approach=None):
    """Palm / proximal-link clearance from the held object, for the IK (None when not configured)."""
    cl = params.get("clearance", {}).get(side)
    if not cl:
        return None
    part = cl["part"]
    obj = demo.objects[part] if part in demo.objects else None
    body = model.body(f"object_{part}").id
    obj_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == body and model.geom_contype[g]]
    names = [f"{side}_{b}" for b in cl["bodies"]]
    geoms = [g for g in range(model.ngeom) if model.geom_contype[g] and model.body(int(model.geom_bodyid[g])).name in names]
    anames = [f"{side}_{b}" for b in cl.get("approach_bodies", [])]
    approach_geoms = [g for g in range(model.ngeom)
                      if model.geom_contype[g] and model.body(int(model.geom_bodyid[g])).name in anames]
    pos, quat = demo.part_pose(part)
    if approach is None:
        approach = np.zeros(len(pos), bool)
    return dict(approach=approach, approach_geoms=approach_geoms, part_pos=np.asarray(pos), part_quat=np.asarray(quat), joint=obj.root_joint if obj else f"object_{part}_free",
                axis_index=cl.get("axis", 2), geoms=geoms, obj_geoms=obj_geoms, margin=cl["margin_m"],
                weight=cl["weight"], active_radius=cl["active_radius_m"])


def build_plan(task, params):
    model = mujoco.MjModel.from_xml_path(str(task.path / "scene.xml"))
    demo, sem = task.demo, task.robot.semantics
    plan = {"time_s": np.asarray(demo.time_s, float), "hands": {}}
    dt = float(np.median(np.diff(plan["time_s"])))
    for side in task.hand_sides:
        joints = sem["hands"][side]["fingers"]["joints"]
        squeeze, approach = None, None
        sq = params.get("squeeze", {}).get(side)
        if sq:
            part = sq["part"]
            pos, quat = demo.part_pose(part)
            weight = grasp_schedule(plan["time_s"], np.asarray(pos), np.asarray(quat), sq)
            lift, _ = motion_interval(plan["time_s"], np.asarray(pos), np.asarray(quat))
            approach = plan["time_s"] < lift - sq["close_before_s"] + sq.get("approach_extra_s", 0.0)
            squeeze = dict(part_pos=np.asarray(pos), part_quat=np.asarray(quat), weight=weight,
                           delta=sq["delta_m"], radius=sq["radius_m"], axis_index=sq.get("axis", 2),
                           finger_scale=sq.get("finger_scale"))
        r = retarget(model, demo, side, joints, squeeze=squeeze, clearance=clearance_spec(model, demo, side, params, approach))
        flex = np.array([any(tok in j for tok in FLEX_TOKENS) for j in joints], float)
        grip = np.zeros(len(plan["time_s"]))
        for part, gain in params.get("grip", {}).get(side, {}).items():
            grip = np.maximum(grip, gain * smooth_ramp(contact_window(demo, side, part), dt, params["ramp_s"]))
        plan["hands"][side] = dict(pos=r["pos"], quat=r["quat"], q=r["q"], joints=joints, flex=flex, grip=grip,
                                   kp_err=r["kp_err"], tip_err=r["tip_err"], ik_targets=r["targets"])
        fb = params.get("feedback", {}).get(side)
        if fb:
            pos, quat = demo.part_pose(fb["part"])
            pos, quat = np.asarray(pos), np.asarray(quat)
            lift, place = motion_interval(plan["time_s"], pos, quat)
            ts = plan["time_s"]
            w = np.clip((ts - (lift + fb["start_after_s"])) / fb["ramp_s"], 0, 1) * \
                np.clip(((place - fb["stop_before_s"]) - ts) / fb["ramp_s"], 0, 1)
            human = np.asarray(demo.hands[side].joints_m)[:, MANO_KEYPOINT_INDICES]
            pivot = human[:, [r for r in fb.get("pivot_rows", [4, 8, 12])]].mean(axis=1)
            fz = fb.get("freeze")
            if fz:
                # Hold the contact fingers at their post-lift configuration while the object is carried.
                i0 = int(np.searchsorted(ts, lift + fz["after_lift_s"]))
                wf = np.clip((ts - ts[i0]) / 0.3, 0, 1) * np.clip(((place - fz["before_place_s"]) - ts) / 0.3, 0, 1)
                fingers = fz["fingers"]
                cols = [k for k, j in enumerate(joints) if any(f"_{f}_" in j for f in fingers)]
                q = plan["hands"][side]["q"].copy()
                if fz.get("mode", "snapshot") == "mean":
                    held = q[wf > 0.99][:, cols].mean(axis=0)
                else:
                    held = q[i0, cols]
                q[:, cols] = (1 - wf[:, None]) * q[:, cols] + wf[:, None] * held[None]
                plan["hands"][side]["q"] = q
            plan["hands"][side]["feedback"] = dict(part_pos=pos, part_quat=quat, weight=w, pivot=pivot,
                                                   part_slerp=Slerp(ts, Rotation.from_quat(quat, scalar_first=True)))
    plan["model"] = model
    return plan


class Tracker:
    """Samples the plan at the control clock with a small lead to compensate servo lag."""

    def __init__(self, plan, hello, params):
        self.plan, self.params = plan, params
        self.t = plan["time_s"]
        self.names = hello["joint_names"]
        self.controls = hello["joint_controls"]
        self.slerp = {s: Slerp(self.t, Rotation.from_quat(h["quat"], scalar_first=True))
                      for s, h in plan["hands"].items()}
        lo = {n: r[0] for n, r, l in zip(hello["joint_names"], hello["ctrl_range"], hello["ctrl_limited"]) if l}
        hi = {n: r[1] for n, r, l in zip(hello["joint_names"], hello["ctrl_range"], hello["ctrl_limited"]) if l}
        self.lo, self.hi = lo, hi
        self.ik = {s: HandIK(plan["model"], s, h["joints"]) for s, h in plan["hands"].items() if "feedback" in h}

    def feedback_bodies(self):
        return sorted({self.params["feedback"][s]["body"] for s, h in self.plan["hands"].items() if "feedback" in h})

    def wrist_pose(self, frame, side):
        """Observed wrist pose (7) of `side` from robot_q, using the hello joint layout."""
        col = 0
        for name, control in zip(self.names, self.controls):
            width = 7 if control == "pose" else 1
            if name == f"{side}_wrist_joint":
                return np.asarray(frame["robot_q"][col:col + 7], float)
            col += width
        raise KeyError(side)

    def correct(self, side, tq, pos, quat, frame, state):
        """Object-centric wrist correction: estimate the in-hand object offset X = H^-1 O from observations
        (low-pass filtered), and move the commanded wrist toward Ref(tq) X^-1, gain-scaled and clipped."""
        h = self.plan["hands"][side]
        fb, cfg = h["feedback"], self.params["feedback"][side]
        w = float(np.interp(tq, self.t, fb["weight"]))
        if w <= 0 or frame is None:
            state.pop(side, None)
            return pos, quat
        obs = frame["bodies"][cfg["body"]]
        H = self.wrist_pose(frame, side)
        Rh = Rotation.from_quat(H[3:7], scalar_first=True)
        Ro = Rotation.from_quat(obs[3:7], scalar_first=True)
        x_rot = Rh.inv() * Ro
        x_pos = Rh.inv().apply(np.asarray(obs[:3]) - H[:3])
        if side in state:
            a = cfg["filter"]
            pr, pp = state[side]
            x_rot = Slerp([0, 1], Rotation.concatenate([pr, x_rot]))(a)
            x_pos = (1 - a) * pp + a * x_pos
        state[side] = (x_rot, x_pos)
        ref_rot = fb["part_slerp"](tq)
        ref_pos = np.array([np.interp(tq, self.t, fb["part_pos"][:, k]) for k in range(3)])
        des_rot = ref_rot * x_rot.inv()
        des_pos = ref_pos - des_rot.apply(x_pos)
        plan_rot = Rotation.from_quat(quat, scalar_first=True)
        plan_pos = np.asarray(pos)
        # Correction as a rotation about the reference pinch centre (the human grasp contacts, so fingertips
        # barely move) plus a small residual translation.
        if cfg.get("pivot", "object") == "contacts":
            centre = np.array([np.interp(tq, self.t, fb["pivot"][:, k]) for k in range(3)])
        else:
            centre = ref_pos
        d_rot = (des_rot * plan_rot.inv()).as_rotvec()
        ang = np.linalg.norm(d_rot)
        k = cfg["gain"] * w
        lim = np.radians(cfg["max_rot_deg"])
        dead = np.radians(cfg.get("deadband_deg", 0.0))
        # Only the part of the error beyond the deadband is corrected (hand budget is spent only when needed).
        excess = max(ang - dead, 0.0)
        d_rot = d_rot * (min(k * excess, lim) / max(ang, 1e-9))
        Rc = Rotation.from_rotvec(d_rot)
        rotated = centre + Rc.apply(plan_pos - centre)
        full = des_rot * plan_rot.inv()
        trans = des_pos - (centre + full.apply(plan_pos - centre))
        trans = trans * k * cfg.get("trans_gain", 1.0)
        n = np.linalg.norm(trans)
        if n > cfg["max_pos_m"]:
            trans *= cfg["max_pos_m"] / n
        new_rot = Rc * plan_rot
        return list(rotated + trans), new_rot.as_quat(scalar_first=True)

    def targets(self, time_s, frame=None, state=None):
        tq = float(np.clip(time_s + self.params["lead_s"], self.t[0], self.t[-1]))
        tf = float(np.clip(time_s + self.params["finger_lead_s"], self.t[0], self.t[-1]))
        out = {}
        for side, h in self.plan["hands"].items():
            pos = [float(np.interp(tq, self.t, h["pos"][:, k])) for k in range(3)]
            quat = self.slerp[side](tq).as_quat(scalar_first=True)
            refit = None
            if "feedback" in h and state is not None:
                plan_pos = np.array(pos)
                pos, quat = self.correct(side, tq, pos, quat, frame, state)
                pos = [float(v) for v in pos]
                cfg = self.params["feedback"][side]
                if cfg.get("refit_fingers") and np.linalg.norm(np.array(pos) - plan_pos) > 1e-4:
                    i = int(round(np.interp(tf, self.t, np.arange(len(self.t)))))
                    q0 = np.array([np.interp(tf, self.t, h["q"][:, k]) for k in range(len(h["joints"]))])
                    rows = [r for f, rr in zip(("thumb", "index", "middle", "ring", "pinky"),
                                               ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)))
                            if f in cfg["refit_fingers"] for r in rr]
                    refit = self.ik[side].solve_fingers(h["ik_targets"][i], np.array(pos), np.asarray(quat), q0, rows=rows)
            out[f"{side}_wrist_joint"] = pos + [float(v) for v in quat]
            grip = float(np.interp(tf, self.t, h["grip"]))
            for k, name in enumerate(h["joints"]):
                v = float(np.interp(tf, self.t, h["q"][:, k])) if refit is None else float(refit[k])
                v += grip * h["flex"][k]
                if name in self.lo:
                    v = min(max(v, self.lo[name]), self.hi[name])
                out[name] = v
        return out
