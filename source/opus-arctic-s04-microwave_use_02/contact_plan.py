"""Offline contact analysis of the reference: which fingers touch the object and which hand carries it.

Uses the object's collision-mesh vertices (from the task's MuJoCo model) placed at the reference part poses.
Outputs per frame and hand:
  near[T, 5]   - distance of each reference fingertip (and its distal keypoint) to the nearest object vertex (m)
  support[T]   - fraction of the hand's keypoints that lie below the object's bottom face inside its footprint
  load[T, 3]   - world force the hands must apply to the object to follow the reference: m (a_ref - g)
"""
import numpy as np
import mujoco

TIPS = [4, 8, 12, 16, 20]


def quat_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def body_vertices(model, body_name):
    """Collision-geometry mesh vertices of one body, in the body frame."""
    bid = model.body(body_name).id
    pts = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != bid or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
            continue
        mid = model.geom_dataid[g]
        v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
        pts.append(v @ quat_mat(model.geom_quat[g]).T + model.geom_pos[g])
    return np.concatenate(pts) if pts else np.zeros((0, 3))


def analyse(model, demo, targets, sides):
    T = len(demo.time_s)
    parts = demo.part_order
    objs = demo.objects[parts[0]]
    verts = {p: body_vertices(model, objs.parts[p]) for p in parts}
    root = objs.parts[parts[0]]
    mass = sum(model.body_subtreemass[model.body(root).id] for _ in [0])
    pos0, q0 = demo.part_pose(parts[0])
    bottom_local = verts[parts[0]][:, 2].min()
    lo_xy, hi_xy = verts[parts[0]][:, :2].min(0), verts[parts[0]][:, :2].max(0)
    near = {s: np.zeros((T, 5)) for s in sides}
    support = {s: np.zeros(T) for s in sides}
    for t in range(T):
        world = []
        for p in parts:
            pp, qq = demo.part_pose(p)
            world.append(verts[p] @ quat_mat(qq[t]).T + pp[t])
        world = np.concatenate(world)
        R = quat_mat(q0[t])
        for s in sides:
            k = targets[s][t]
            for f, i in enumerate(TIPS):
                pts = k[[i, i - 1]]
                near[s][t, f] = np.linalg.norm(pts[:, None] - world[None], axis=-1).min()
            loc = (k - pos0[t]) @ R
            inside = np.all((loc[:, :2] > lo_xy - 0.01) & (loc[:, :2] < hi_xy + 0.01), axis=1)
            support[s][t] = np.mean(inside & (loc[:, 2] < bottom_local + 0.015))
    dt = float(demo.time_s[1] - demo.time_s[0])
    acc = np.gradient(np.gradient(pos0, dt, axis=0), dt, axis=0)
    k = np.ones(9) / 9
    acc = np.stack([np.convolve(np.pad(acc[:, j], 4, mode="edge"), k, mode="valid") for j in range(3)], axis=1)
    load = mass * (acc + np.array([0, 0, 9.81]))
    return near, support, load, mass, pos0[:, 2]


def lever_shares(model, demo, targets, sides, near, support, contact_m=0.03):
    """Per-frame share of the object load carried by each hand: hands in contact (a fingertip within contact_m of
    the object, or lying under it) split the load by the lever rule about the object's centre of mass, measured
    horizontally between the palm centres; a single hand in contact carries everything."""
    T = len(demo.time_s)
    objs = demo.objects[demo.part_order[0]]
    bid = model.body(objs.parts[demo.part_order[0]]).id
    com_local = model.body_ipos[bid]
    pos0, q0 = demo.part_pose(demo.part_order[0])
    shares = {s: np.zeros(T) for s in sides}
    palm_idx = [0, 1, 5, 9, 13, 17]
    for t in range(T):
        com = quat_mat(q0[t]) @ com_local + pos0[t]
        active = [s for s in sides if near[s][t].min() < contact_m or support[s][t] > 0.1]
        if len(active) == 1:
            shares[active[0]][t] = 1.0
        elif len(active) == 2:
            a, b = (targets[s][t][palm_idx].mean(0)[:2] for s in active)
            d = b - a
            L2 = float(d @ d)
            u = 0.5 if L2 < 1e-6 else float(np.clip((com[:2] - a) @ d / L2, 0.15, 0.85))
            shares[active[0]][t], shares[active[1]][t] = 1 - u, u
    return shares


PALM = [0, 1, 5, 9, 13, 17]


def clamp_plan(demo, targets, sides, near, support, min_span=0.24, side_z=0.11):
    """Bimanual clamp phases: both palms beside the object (not under it, not on top), facing each other across
    it with a span > min_span. Returns weight[T] (smoothed 0..1) and per-hand unit inward directions dir[side][T,3].
    Load shares: a hand under the object carries in proportion to how much it lies under it; otherwise the
    clamping hands share the load equally."""
    T = len(demo.time_s)
    pos0, q0 = demo.part_pose(demo.part_order[0])
    w = np.zeros(T)
    dirs = {s: np.zeros((T, 3)) for s in sides}
    shares = {s: np.zeros(T) for s in sides}
    for t in range(T):
        R = quat_mat(q0[t])
        palms = {s: targets[s][t][PALM].mean(0) for s in sides}
        if len(sides) == 2:
            a, b = palms[sides[0]], palms[sides[1]]
            d = b - a
            span = np.linalg.norm(d)
            la, lb = (a - pos0[t]) @ R, (b - pos0[t]) @ R
            touching = all(near[s][t].min() < 0.03 for s in sides)
            beside = all(-side_z < l[2] < 0.03 for l in (la, lb))
            if touching and beside and span > min_span:
                w[t] = 1.0
            if span > 1e-6:
                dirs[sides[0]][t], dirs[sides[1]][t] = d / span, -d / span
        under = {s: support[s][t] for s in sides}
        tot = sum(under.values())
        if max(under.values()) > 0.3:
            for s in sides:
                shares[s][t] = under[s] / tot
        elif w[t] > 0:
            for s in sides:
                shares[s][t] = 1.0 / len(sides)
        else:
            act = [s for s in sides if near[s][t].min() < 0.03]
            for s in act:
                shares[s][t] = 1.0 / len(act)
    # Only around carrying: frames where the reference object is lifted, dilated by `pad` frames.
    lifted = pos0[:, 2] > pos0[0, 2] + 0.005
    pad = 15
    near_lift = np.convolve(lifted.astype(float), np.ones(2 * pad + 1), mode="same") > 0
    w = w * near_lift
    k = np.ones(7) / 7
    w = np.convolve(np.pad(w, 3, mode="edge"), k, mode="valid")
    return w, dirs, shares


def door_proximity(model, demo, targets, sides):
    """Per frame and hand: distance (m) of the closest reference fingertip to the articulated part (door), the
    hinge axis (in the root part frame) and the reference hinge angle."""
    obj = demo.objects[demo.part_order[0]]
    if not obj.joints:
        return None
    joint = obj.joints[0]
    child = obj.parts[joint.child]
    verts = body_vertices(model, child)
    pp, qq = demo.part_pose(joint.child)
    T = len(demo.time_s)
    near = {s: np.zeros(T) for s in sides}
    for t in range(T):
        world = verts @ quat_mat(qq[t]).T + pp[t]
        for s in sides:
            tips = targets[s][t][TIPS]
            near[s][t] = np.linalg.norm(tips[:, None] - world[None], axis=-1).min()
    jid = model.joint(joint.mjcf_name).id
    return near, model.jnt_axis[jid].copy(), model.jnt_pos[jid].copy(), np.asarray(joint.position_rad)
