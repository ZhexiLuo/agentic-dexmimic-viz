"""Grasp augmentation of the kinematic plan.

From the retargeted hands placed against the object at its reference pose, find per frame which hand segments touch
(or penetrate) which object part. Hands in contact get
  * `{side}_contact`  (T,)    smooth contact weight in [0, 1],
  * `{side}_part`     (T,)    0 = bottom, 1 = top (the part the hand mostly touches),
  * `{side}_press`    (T, 3)  unit world direction from the palm towards the touched part's centre of mass,
  * `{side}_squeeze`  (T, 22) finger joint offsets that close touching fingers further (grip force from the
    finger position servos).
The controller turns these into wrist pressing (pose servo has no force limit) and finger squeeze.
"""
import numpy as np
import mujoco

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
CLOSE = {"MCP_FE": 0.25, "PIP": 0.35, "DIP": 0.25, "thumb_MCP_FE": 0.2, "thumb_IP": 0.3, "thumb_CMC_FE": 0.1}
MARGIN = 0.03
TOUCH = 0.006


def segment_of(name):
    for f in FINGERS:
        if f"_{f}_" in name:
            return f
    return "palm"


def smooth(x, width):
    k = np.ones(width) / width
    pad = width // 2
    xp = np.pad(x, [(pad, pad)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    return np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 0, xp)[: len(x)]


def contact_table(task, model, plan):
    demo, sem = task.demo, task.robot.semantics
    m = model
    d = mujoco.MjData(m)
    parts = {m.body("object_bottom").id: 0, m.body("object_top").id: 1}
    margin0 = m.geom_margin.copy()
    for g in range(m.ngeom):
        if m.geom_bodyid[g] in parts:
            m.geom_margin[g] = MARGIN
    pb, qb = demo.part_pose("bottom")
    hinge = np.asarray(demo.arrays["joint_hinge_rad"])
    fj = m.joint("object_bottom_free").qposadr[0]
    hj = m.joint("object_hinge").qposadr[0]
    T = len(pb)
    sides = task.hand_sides
    dist = {s: np.full((T, 6, 2), 1.0) for s in sides}  # segments thumb..pinky, palm x part
    seg_index = {f: i for i, f in enumerate(FINGERS)}
    seg_index["palm"] = 5
    body_side = {}
    for b in range(m.nbody):
        n = m.body(b).name
        for s in ("left", "right"):
            if n.startswith(s + "_"):
                body_side[b] = (s, seg_index[segment_of(n)])
    centers = np.zeros((T, 2, 3))
    palms = {s: np.zeros((T, 3)) for s in sides}
    for t in range(T):
        d.qpos[fj:fj + 3] = pb[t]
        d.qpos[fj + 3:fj + 7] = qb[t]
        d.qpos[hj] = hinge[t]
        for s in sides:
            j = m.joint(f"{s}_wrist_joint").qposadr[0]
            d.qpos[j:j + 7] = plan[f"{s}_wrist"][t]
            for n, v in zip(sem["hands"][s]["fingers"]["joints"], plan[f"{s}_fingers"][t]):
                d.qpos[m.joint(n).qposadr[0]] = v
        mujoco.mj_forward(m, d)
        for b, k in parts.items():
            centers[t, k] = d.xipos[b]
        for s in sides:
            palms[s][t] = d.xpos[m.body(sem["hands"][s]["wrist_body"]).id]
        for c in d.contact[: d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom[0]], m.geom_bodyid[c.geom[1]]
            if b1 in parts and b2 in body_side:
                o, r = b1, b2
            elif b2 in parts and b1 in body_side:
                o, r = b2, b1
            else:
                continue
            s, k = body_side[r]
            if s in dist:
                dist[s][t, k, parts[o]] = min(dist[s][t, k, parts[o]], c.dist)
    m.geom_margin[:] = margin0
    return dist, centers, palms


def squeeze_offsets(task, model, plan):
    sem = task.robot.semantics
    dist, centers, palms = contact_table(task, model, plan)
    out = {}
    for s, D in dist.items():
        touch = (D < TOUCH)  # T x 6 x 2
        n_touch = touch.sum(axis=1)  # T x 2
        part = (n_touch[:, 1] > n_touch[:, 0]).astype(float)
        contact = (n_touch.max(axis=1) >= 3).astype(float)
        contact = smooth(contact, 9)
        part = np.round(smooth(part, 9))
        T = len(contact)
        center = centers[np.arange(T), part.astype(int)]
        press = center - palms[s]
        press /= np.linalg.norm(press, axis=1, keepdims=True) + 1e-9
        names = sem["hands"][s]["fingers"]["joints"]
        sq = np.zeros((T, len(names)))
        fing_touch = smooth(touch[:, :5, :].any(axis=2).astype(float), 9)  # T x 5
        for i, n in enumerate(names):
            short = n.split("_", 1)[1]
            f = short.split("_")[0]
            key = short if f == "thumb" else short.split("_", 1)[1]
            delta = CLOSE.get(key, 0.0)
            if f in FINGERS:
                sq[:, i] = delta * fing_touch[:, FINGERS.index(f)] * contact
        out[f"{s}_contact"] = contact
        out[f"{s}_part"] = part
        out[f"{s}_press"] = smooth(press, 9)
        out[f"{s}_squeeze"] = sq
        out[f"{s}_mindist"] = D.min(axis=(1, 2))
    demo = task.demo
    pb, qb = demo.part_pose("bottom")
    pt, qt = demo.part_pose("top")
    out["ref_bottom"] = np.concatenate([pb, qb], 1)
    out["ref_top"] = np.concatenate([pt, qt], 1)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Knob pinch for lid opening: the lid (part "top") has a handle knob near its rim. When a hand's thumb or index tip is
# near the knob in the reference, its thumb tip and index/middle tips are re-targeted to opposite sides of the knob
# (slightly inside it, so the finger servos squeeze), along the reference thumb-index direction in the lid plane.
KNOB_CENTER = np.array([0.155, -0.010, 0.041])  # lid (top body) frame
KNOB_RADIUS = 0.0195
PINCH_RADIUS = 0.016   # contact target radius (< knob radius + pad: squeeze)
PINCH_NEAR = 0.035


def _q_rotate(q, v):
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R @ v, R


def pinch_weights(task, plan):
    demo = task.demo
    pt, qt = demo.part_pose("top")
    out = {}
    for s in task.hand_sides:
        kp = plan[f"{s}_target"]
        T = len(kp)
        w = np.zeros(T)
        u = np.zeros((T, 3))
        for t in range(T):
            _, R = _q_rotate(qt[t], np.zeros(3))
            th = R.T @ (kp[t, 4] - pt[t])
            ix = R.T @ (kp[t, 8] - pt[t])
            if np.linalg.norm(th - KNOB_CENTER) < PINCH_NEAR and np.linalg.norm(ix - KNOB_CENTER) < PINCH_NEAR + 0.01:
                w[t] = 1.0
            d = th - ix
            d[1] = 0.0
            u[t] = d / (np.linalg.norm(d) + 1e-9)
        w = smooth(w, 7)
        out[s] = (w, u)
    return out


def apply_pinch(task, model, plan, iters=40):
    import retarget
    demo, sem = task.demo, task.robot.semantics
    pt, qt = demo.part_pose("top")
    weights = pinch_weights(task, plan)
    extra = {}
    for s, (w, u) in weights.items():
        hand = sem["hands"][s]
        ik = retarget.HandIK(model, s, hand["fingers"]["joints"], hand["wrist_body"])
        mano_q = np.asarray(demo.hands[s].mano_quat)[:, 0]
        q = model.qpos0.copy()
        tgt_all = plan[f"{s}_target"]
        for t in np.nonzero(w > 0.01)[0]:
            _, R = _q_rotate(qt[t], np.zeros(3))
            c = pt[t] + R @ KNOB_CENTER
            uw = R @ u[t]
            tgt = tgt_all[t].copy()
            new_th = c + uw * PINCH_RADIUS
            new_ix = c - uw * PINCH_RADIUS
            tgt[4] = (1 - w[t]) * tgt[4] + w[t] * new_th
            tgt[8] = (1 - w[t]) * tgt[8] + w[t] * new_ix
            tgt[12] = (1 - w[t]) * tgt[12] + w[t] * (new_ix + 0.6 * (tgt[12] - tgt[8]))
            q[ik.qadr:ik.qadr + 7] = plan[f"{s}_wrist"][t]
            q[ik.fq] = plan[f"{s}_fingers"][t]
            Rw = retarget.quat_to_mat(mano_q[t]) @ retarget.MANO_AXES[s].T
            q = ik.solve(q, tgt, Rw, iters=iters, tip_w=3.0, prior=plan[f"{s}_fingers"][t], prior_w=0.01)
            plan[f"{s}_wrist"][t] = q[ik.qadr:ik.qadr + 7]
            plan[f"{s}_fingers"][t] = q[ik.fq]
            plan[f"{s}_keypoints"][t] = ik.keypoints(q)
        extra[f"{s}_pinch"] = w
    return extra
