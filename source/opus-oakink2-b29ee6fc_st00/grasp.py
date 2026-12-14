"""Grasp-aware re-planning on top of the kinematic keypoint retargeting.

Right hand (holds the spoon from frame 0): the human rotates the spoon inside the hand by up to ~35 deg relative to
the wrist, which a position-controlled robot hand cannot reproduce reliably. Instead the robot keeps a *fixed
grasp* (thumb / index / middle frozen at the frame-0 grasp, plus a small squeeze bias) and the wrist pose is solved
per frame so that the rigidly held spoon follows its reference pose, traded off against the human keypoints
(object-centric IK with virtual spoon points attached to the wrist). The grasp transform is measured by a short
local physics settle of the initial grasp.

Left hand (rests next to the bowl): keypoint IK with a clearance constraint against the bowl so the robot does not
push it.

Both hands keep a clearance from the static jar and the bowl (except the spoon-holding fingers).
"""

import json
import os

import numpy as np
import mujoco

from retarget_ik import HandIK, quat_to_mat, mat_to_quat

SPOON = "o02_0030_00002"
BOWL = "c12001"
JAR_BODY = "object_o02_0015_00020"
GRASP_FINGERS = ("thumb", "index", "middle")

PARAMS = {
    "obj_weight": 25.0,         # weight of each virtual spoon point vs. one hand keypoint
    "tip_weight": 6.0, 
    "gap_left": 0.003,         # clearance of the left hand from the bowl (m)
    "gap_right": 0.008,        # clearance of the right hand and held spoon from the bowl / jar (m)
    "avoid_weight": 200.0,
    "squeeze": {},             # joint -> extra flexion (rad) for the frozen grasp fingers
    "settle_s": 1.0,
    "spoon_pts_long": 0.07,
    "spoon_pts_lat": 0.03,
}


def params():
    p = json.loads(json.dumps(PARAMS))
    if os.environ.get("PLAN_PARAMS"):
        p.update(json.loads(os.environ["PLAN_PARAMS"]))
    return p


def collision_geoms(model, body_pred):
    return [g for g in range(model.ngeom)
            if body_pred(model.body(model.geom_bodyid[g]).name)
            and (model.geom_contype[g] or model.geom_conaffinity[g])]


def near_pairs(model, data, hand_geoms, other_geoms, margin):
    """Geom pairs whose bounding spheres are within margin."""
    out = []
    for g1 in hand_geoms:
        for g2 in other_geoms:
            dist = np.linalg.norm(data.geom_xpos[g1] - data.geom_xpos[g2])
            if dist < model.geom_rbound[g1] + model.geom_rbound[g2] + margin:
                out.append((g1, g2))
    return out


def set_objects(model, q, ref, t):
    for part in (BOWL, SPOON):
        j = model.joint(f"object_{part}_free")
        a = j.qposadr[0]
        q[a:a + 3] = ref[f"obj_{part}_pos"][t]
        q[a + 3:a + 7] = ref[f"obj_{part}_quat"][t]


def spoon_local_points(model, p):
    b = model.body(f"object_{SPOON}").id
    R = quat_to_mat(model.body_iquat[b])
    I = model.body_inertia[b]
    order = np.argsort(I)  # smallest inertia -> long axis
    a_long, a2, a3 = (R[:, order[0]], R[:, order[1]], R[:, order[2]])
    c = model.body_ipos[b]
    L, W = p["spoon_pts_long"], p["spoon_pts_lat"]
    return np.array([c + L * a_long, c - L * a_long, c + W * a2, c - W * a2, c + W * a3, c - W * a3])


def settle_grasp(model, task, ref, W0, F, settle_s, log, F_target=None):
    """Simulate the initial grasp held still; return the spoon pose in the right wrist frame (pos, R)."""
    from localsim import LocalSim
    sem = task.robot.semantics
    sim = LocalSim(model, task)
    init = {}
    for side in ("left", "right"):
        init[f"{side}_wrist_joint"] = list(W0[side])
        for n, v in zip(sem["hands"][side]["fingers"]["joints"], F[side]):
            init[n] = float(v)
    sim.reset(init, task.initial_object_state)
    if F_target is not None:
        tg = dict(init)
        for side in ("left", "right"):
            for n, v in zip(sem["hands"][side]["fingers"]["joints"], F_target[side]):
                tg[n] = float(v)
        sim.set_targets(tg)
    sim.step(int(settle_s / model.opt.timestep))
    w = sim.body_pose("right_hand_C_MC")
    s = sim.body_pose(f"object_{SPOON}")
    Rw = quat_to_mat(w[3:])
    pos, R = Rw.T @ (s[:3] - w[:3]), Rw.T @ quat_to_mat(s[3:])
    Rw0 = quat_to_mat(np.asarray(W0["right"][3:]))
    p0 = Rw0.T @ (ref[f"obj_{SPOON}_pos"][0] - W0["right"][:3])
    R0 = Rw0.T @ quat_to_mat(ref[f"obj_{SPOON}_quat"][0])
    ang = np.degrees(np.arccos(np.clip((np.trace(R0.T @ R) - 1) / 2, -1, 1)))
    log(f"[grasp] settled spoon offset vs. initial: {np.linalg.norm(pos - p0)*100:.2f} cm, {ang:.1f} deg")
    return pos, R


def adjust_plan(model, task, ref, plan, log=print):
    p = params()
    sem = task.robot.semantics
    T = len(ref["time_s"])
    data = mujoco.MjData(model)
    out = {}
    jar_geoms = collision_geoms(model, lambda n: n == JAR_BODY)
    bowl_geoms = collision_geoms(model, lambda n: n == f"object_{BOWL}")
    spoon_geoms = collision_geoms(model, lambda n: n == f"object_{SPOON}")
    spoon_body = model.body(f"object_{SPOON}").id
    spoon_adr = model.joint(f"object_{SPOON}_free").qposadr[0]
    weights = np.ones(21)
    weights[[4, 8, 12, 16, 20]] = p["tip_weight"]
    weights[0] = 2.0

    # Right hand frozen grasp fingers (+ squeeze)
    rnames = sem["hands"]["right"]["fingers"]["joints"]
    fixed = np.array([any(f"_{g}_" in n for g in GRASP_FINGERS) for n in rnames])
    F0r = plan["right"][1][0].copy()
    squeeze = np.zeros(len(rnames))
    for i, n in enumerate(rnames):
        if n in p["squeeze"]:
            squeeze[i] = p["squeeze"][n]
    W0 = {s: plan[s][0][0] for s in plan}
    F0 = {"left": plan["left"][1][0], "right": F0r}
    hi_r = np.array([model.jnt_range[model.joint(n).id][1] for n in rnames])
    lo_r = np.array([model.jnt_range[model.joint(n).id][0] for n in rnames])
    F0sq = {"left": F0["left"], "right": np.clip(F0r + squeeze, lo_r, hi_r)}
    g_pos, g_R = settle_grasp(model, task, ref, W0, F0, p["settle_s"], log, F_target=F0sq)
    local_spoon = spoon_local_points(model, p)                  # in the spoon body frame
    local_in_wrist = g_pos + local_spoon @ g_R.T               # in the wrist frame (rigid grasp)

    for side in ("left", "right"):
        hand = sem["hands"][side]
        ik = HandIK(model, side, hand["fingers"]["joints"], hand["wrist_body"])
        hand_geoms = collision_geoms(model, lambda n, s=side: n.startswith(f"{s}_"))
        if side == "right":
            # fingers holding the spoon may touch it; keep the rest of the hand away from bowl and jar
            others = bowl_geoms + jar_geoms
            gap = p["gap_right"]
        else:
            others = bowl_geoms + jar_geoms
            gap = p["gap_left"]
        W, F = plan[side]
        W, F = W.copy(), F.copy()
        q = model.qpos0.copy()
        q[ik.free_qadr:ik.free_qadr + 7] = W[0]
        q[ik.f_qadr] = F0[side]
        target = ref[f"hand_{side}_keypoints_m"]
        rest = np.clip(np.zeros(len(ik.f_qadr)), ik.lo, ik.hi)
        errs = []
        for t in range(T):
            set_objects(model, q, ref, t)
            data.qpos[:] = q
            mujoco.mj_kinematics(model, data)
            pairs = near_pairs(model, data, hand_geoms, others, 0.03)
            if side == "right":
                pairs += [(a, b) for a, b in near_pairs(model, data, spoon_geoms, jar_geoms + bowl_geoms, 0.03)]
            avoid = (pairs, gap, p["avoid_weight"]) if pairs else None
            if side == "right":
                Rs = quat_to_mat(ref[f"obj_{SPOON}_quat"][t])
                tgt = ref[f"obj_{SPOON}_pos"][t] + local_spoon @ Rs.T
                q[ik.f_qadr[fixed]] = F0r[fixed]
                ik.solve(q, target[t], weights, iters=60 if t == 0 else 20, finger_reg=1e-4, finger_rest=rest,
                         fixed=fixed, extra=(local_in_wrist, tgt, p["obj_weight"]), avoid=avoid,
                         attached=(spoon_body, spoon_adr, g_pos, g_R))
            else:
                ik.solve(q, target[t], weights, iters=60 if t == 0 else 20, finger_reg=1e-4, finger_rest=rest,
                         avoid=avoid)
            W[t] = ik.wrist_pose(q)
            F[t] = ik.fingers(q)
            kp = ik.keypoints(q)
            e = np.linalg.norm(kp - target[t], axis=1)
            row = [e.mean(), e[[4, 8, 12, 16, 20]].mean()]
            if side == "right":
                Rw = quat_to_mat(W[t][3:])
                Rsp = Rw @ g_R
                Rs = quat_to_mat(ref[f"obj_{SPOON}_quat"][t])
                row.append(np.degrees(np.arccos(np.clip((np.trace(Rsp.T @ Rs) - 1) / 2, -1, 1))))
                row.append(np.linalg.norm(W[t][:3] + Rw @ g_pos - ref[f"obj_{SPOON}_pos"][t]))
            errs.append(row)
        errs = np.array(errs)
        msg = (f"[grasp-ik] {side}: kp mean {errs[:,0].mean()*100:.2f} max {errs[:,0].max()*100:.2f} cm, "
               f"tip mean {errs[:,1].mean()*100:.2f} max {errs[:,1].max()*100:.2f} cm")
        if side == "right":
            msg += f", planned spoon rot err max {errs[:,2].max():.1f} deg, pos max {errs[:,3].max()*100:.2f} cm"
        log(msg)
        if side == "right":
            ramp = np.clip(np.arange(T) / 9.0, 0, 1)[:, None]
            F = np.clip(F + ramp * squeeze[None], lo_r, hi_r)
        out[side] = (W, F)
    out["right_fingers_init"] = F0r
    out["grasp"] = (g_pos, g_R)
    return out
