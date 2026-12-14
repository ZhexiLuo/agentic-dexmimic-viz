"""Contact-gated finger squeeze.

When a human fingertip is within `near_m` of the reference object surface, the corresponding robot finger's
flexion targets are pushed further closed by `gain` radians (smoothly ramped). The weak position servos then
press the finger onto the object with roughly kp * gain of torque, producing grip force instead of a light touch,
while the finger stays geometrically close to the reference (the object stops it).
"""
import numpy as np
import mujoco

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
FLEX = {
    "thumb": ["thumb_CMC_FE", "thumb_MCP_FE", "thumb_IP"],
    "index": ["index_MCP_FE", "index_PIP", "index_DIP"],
    "middle": ["middle_MCP_FE", "middle_PIP", "middle_DIP"],
    "ring": ["ring_MCP_FE", "ring_PIP", "ring_DIP"],
    "pinky": ["pinky_MCP_FE", "pinky_PIP", "pinky_DIP"],
}
TIP_IDX = [4, 8, 12, 16, 20]
MANO_TO_BENCH = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]


def quat_rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def object_points(model, body):
    """Collision-mesh vertices of one object body, in the body frame."""
    bid = model.body(body).id
    pts = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != bid or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
            continue
        mid = model.geom_dataid[g]
        v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
        pts.append(v @ quat_rot(model.geom_quat[g]).T + model.geom_pos[g])
    pts = np.concatenate(pts)
    if len(pts) > 1500:
        pts = pts[np.random.default_rng(0).choice(len(pts), 1500, replace=False)]
    return pts


def contact_schedule(model, task, near_m=0.025):
    """Per side, (T,5) soft contact indicator of each human fingertip with the reference object."""
    demo = task.demo
    # Only the root body pose is needed for distances; the hinge part is small.
    pos, quat = demo.part_pose(demo.part_order[0])
    pts = object_points(model, f"object_{demo.part_order[0]}")
    try:
        p2, q2 = demo.part_pose(demo.part_order[1])
        pts2 = object_points(model, f"object_{demo.part_order[1]}")
    except Exception:
        p2 = None
    out = {}
    for side in task.hand_sides:
        kp = np.asarray(demo.hands[side].joints_m)[:, MANO_TO_BENCH]
        T = len(kp)
        dist = np.zeros((T, 5))
        for t in range(T):
            w = pos[t] + pts @ quat_rot(quat[t]).T
            if p2 is not None:
                w = np.concatenate([w, p2[t] + pts2 @ quat_rot(q2[t]).T])
            dist[t] = np.linalg.norm(kp[t, TIP_IDX][:, None] - w[None], axis=-1).min(1)
        c = np.clip((near_m * 1.6 - dist) / (near_m * 0.6), 0.0, 1.0)
        out[side] = c
    return out


def squeeze_offsets(model, task, ik, gain, ramp_frames=6):
    sem = task.robot.semantics
    sched = contact_schedule(model, task)
    offsets = {}
    for side in task.hand_sides:
        names = sem["hands"][side]["fingers"]["joints"]
        c = sched[side]
        # smooth ramp in time
        ker = np.ones(ramp_frames) / ramp_frames
        c = np.stack([np.convolve(np.pad(c[:, i], ramp_frames, mode="edge"), ker, "same")[ramp_frames:-ramp_frames]
                      for i in range(5)], 1)
        off = np.zeros((len(c), len(names)))
        for f, finger in enumerate(FINGERS):
            for j in FLEX[finger]:
                off[:, names.index(f"{side}_{j}")] = gain * c[:, f]
        offsets[side] = off
    return offsets


def wrist_push_offsets(model, task, push_m, ramp_frames=6):
    """Per side, (T,3) world offset of the wrist target toward the bottle's long axis while the human hand
    touches the object (contact gate = mean fingertip contact indicator). Both hands pushing inwards squeeze
    the object between them through the stiff pose servos (kp * push_m of normal force per hand)."""
    demo = task.demo
    root = demo.part_order[0]
    pos, quat = demo.part_pose(root)
    pts = object_points(model, f"object_{root}")
    centre = pts.mean(0)
    # principal axis of the root part
    u, s, vt = np.linalg.svd(pts - centre, full_matrices=False)
    axis = vt[0]
    proj = (pts - centre) @ axis
    lo, hi = proj.min() + 0.02, proj.max() - 0.02
    sched = contact_schedule(model, task)
    out = {}
    for side in task.hand_sides:
        kp = np.asarray(demo.hands[side].joints_m)[:, MANO_TO_BENCH]
        palm = kp[:, [0, 5, 9, 13, 17]].mean(1)
        c = sched[side].max(1) * 0.5 + sched[side].mean(1) * 0.5
        ker = np.ones(ramp_frames) / ramp_frames
        c = np.convolve(np.pad(c, ramp_frames, mode="edge"), ker, "same")[ramp_frames:-ramp_frames]
        off = np.zeros((len(kp), 3))
        for t in range(len(kp)):
            Rm = quat_rot(quat[t])
            cw = pos[t] + Rm @ centre
            aw = Rm @ axis
            s_ = np.clip(np.dot(palm[t] - cw, aw), lo, hi)
            near = cw + s_ * aw
            v = near - palm[t]
            n = np.linalg.norm(v)
            if n > 1e-6:
                off[t] = push_m * c[t] * v / n
        out[side] = off
    return out
