"""Object-object clearance for the carried card.

In the reference the card is pressed flat onto the face of the slab (o54) and its collision hulls penetrate the slab
hulls by up to ~1.5 cm. In physics that contact knocks the card out of the pinch and pushes the slab. We compute, per
frame, the smallest shift of the card along the slab's face normal (towards the card side) that leaves at most
`allow` m of penetration, then smooth it in time; the carrying hand's keypoint targets are shifted by the same amount.
"""
import numpy as np
import mujoco
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation as R


def separation_offsets(task, carried, other, allow=0.002, sigma=5.0, step=2):
    m = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    d = mujoco.MjData(m)
    m.geom_contype[[g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(("left_", "right_"))]] = 0
    m.geom_conaffinity[[g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(("left_", "right_"))]] = 0
    demo = task.demo
    ac = m.jnt_qposadr[m.joint(f"object_{carried}_free").id]
    ao = m.jnt_qposadr[m.joint(f"object_{other}_free").id]
    bc, bo = m.body("object_" + carried).id, m.body("object_" + other).id
    pc, qc = demo.part_pose(carried)
    po, qo = demo.part_pose(other)
    T = len(pc)

    def pen(t, off):
        d.qpos[ac:ac + 3], d.qpos[ac + 3:ac + 7] = pc[t] + off, qc[t]
        d.qpos[ao:ao + 3], d.qpos[ao + 3:ao + 7] = po[t], qo[t]
        mujoco.mj_forward(m, d)
        p = [c.dist for c in d.contact[:d.ncon] if {m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]} == {bc, bo}]
        return min(p) if p else 0.0

    mag = np.zeros(T)
    normal = np.zeros((T, 3))
    for t in range(0, T, step):
        if pen(t, np.zeros(3)) >= -allow:
            continue
        axes = R.from_quat(qo[t], scalar_first=True).as_matrix()
        best = (np.inf, None)
        for n in [s * axes[:, k] for k in range(3) for s in (1, -1)]:
            if pen(t, n * 0.05) < -allow:
                continue
            lo, hi = 0.0, 0.05
            for _ in range(12):
                mid = (lo + hi) / 2
                if pen(t, n * mid) >= -allow:
                    hi = mid
                else:
                    lo = mid
            if hi < best[0]:
                best = (hi, n)
        if best[1] is not None:
            mag[t], normal[t] = best
    idx = np.arange(0, T, step)
    mag = np.interp(np.arange(T), idx, mag[idx])
    for k in range(3):
        normal[:, k] = np.interp(np.arange(T), idx, normal[idx, k])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    mag_s = gaussian_filter1d(maximum_filter1d(mag, size=int(3 * sigma) + 1), sigma)
    return normal * mag_s[:, None]


def hand_separation_offsets(task, side, X, other, allow=-0.003, sigma=5.0, step=2):
    """Smallest rigid shift (along the other object's axes) of a retargeted hand X (T,28) keeping its geometry at
    least -allow away from the object's collision hulls at the reference pose; smoothed in time."""
    from retarget import HandModel
    m = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    hm = HandModel(m, side)
    d = hm.d
    demo = task.demo
    ao = m.jnt_qposadr[m.joint(f"object_{other}_free").id]
    bo = m.body("object_" + other).id
    hand_bodies = {b for b in range(m.nbody) if m.body(b).name.startswith(side + "_")}
    po, qo = demo.part_pose(other)
    # park every other object far away
    for o in demo.part_order:
        if o != other:
            a = m.jnt_qposadr[m.joint(f"object_{o}_free").id]
            d.qpos[a:a + 3] = [10.0, 10.0, 10.0]
    m.opt.disableflags |= 0
    T = len(X)

    def dist(t, off):
        x = X[t].copy()
        x[:3] = x[:3] + off
        d.qpos[ao:ao + 3], d.qpos[ao + 3:ao + 7] = po[t], qo[t]
        hm.fk(x)
        mujoco.mj_collision(m, d)
        best = 1.0
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if (b1 == bo and b2 in hand_bodies) or (b2 == bo and b1 in hand_bodies):
                best = min(best, c.dist)
        return best

    # contacts are only generated within margin; widen margins on the object so near-misses are seen
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == bo:
            m.geom_margin[g] = max(m.geom_margin[g], 0.02)
    mag = np.zeros(T)
    normal = np.zeros((T, 3))
    for t in range(0, T, step):
        if dist(t, np.zeros(3)) >= -allow:
            continue
        axes = R.from_quat(qo[t], scalar_first=True).as_matrix()
        best = (np.inf, None)
        for n in [s * axes[:, k] for k in range(3) for s in (1, -1)]:
            if dist(t, n * 0.05) < -allow:
                continue
            lo, hi = 0.0, 0.05
            for _ in range(12):
                mid = (lo + hi) / 2
                if dist(t, n * mid) >= -allow:
                    hi = mid
                else:
                    lo = mid
            if hi < best[0]:
                best = (hi, n)
        if best[1] is not None:
            mag[t], normal[t] = best
    idx = np.arange(0, T, step)
    mag = np.interp(np.arange(T), idx, mag[idx])
    for k in range(3):
        normal[:, k] = np.interp(np.arange(T), idx, normal[idx, k])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    mag_s = gaussian_filter1d(maximum_filter1d(mag, size=int(3 * sigma) + 1), sigma)
    return normal * mag_s[:, None]
