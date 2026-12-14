"""Object-aware refinement of the kinematic plan: fingertip squeeze toward the reference object surface.

For every frame, each fingertip whose reference position lies within `contact_m` of the reference cuboid surface
gets a new IK target: its closest point on the cuboid surface, pushed inward along the surface normal by
`squeeze_m`. The position servos then press the fingertips into the object to create grip force while the rest
of the hand keeps following the human keypoints. The frame is re-solved with the shifted fingertip targets
(higher weight) and the same wrist-orientation prior, then the plan is smoothed again.
"""

import numpy as np

from retarget import MANO_INDICES, wrist_target_rotation, smooth_plan

TIP_SLOTS = [4, 8, 12, 16, 20]


def quat_apply(q, v):
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return R @ v, R


def box_half_extents(model, body_name):
    """Half extents of the cuboid in its body frame from the collision geom's AABB (mesh)."""
    b = model.body(body_name).id
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == b and model.geom_contype[g]:
            # geom_aabb: center (3) + half sizes (3) in geom frame; geom frame -> body frame rotation
            half = model.geom_aabb[g][3:]
            _, R = quat_apply(model.geom_quat[g], np.zeros(3))
            return np.abs(R) @ half
    raise ValueError("no collision geom")


def closest_on_box(x, half):
    """Closest surface point and outward normal of an axis-aligned box (body frame)."""
    inside = np.all(np.abs(x) <= half)
    if not inside:
        c = np.clip(x, -half, half)
        n = x - c
        n = n / (np.linalg.norm(n) + 1e-12)
        return c, n, np.linalg.norm(x - c)
    gap = half - np.abs(x)
    k = int(np.argmin(gap))
    c = x.copy()
    c[k] = np.sign(x[k]) * half[k]
    n = np.zeros(3)
    n[k] = np.sign(x[k]) or 1.0
    return c, n, -gap[k]


def refine_plan(model, task, plan, solvers, cfg):
    squeeze = cfg.get("squeeze_m", 0.0)
    if squeeze <= 0:
        return plan
    contact = cfg.get("contact_m", 0.015)
    max_shift = cfg.get("max_tip_shift_m", 0.02)
    w_tip = cfg.get("tip_weight", 3.0)
    demo = task.demo
    part = demo.part_order[0]
    pos, quat = demo.part_pose(part)
    half = box_half_extents(model, f"object_{part}")
    out = plan.copy()
    for side, sv in solvers.items():
        h = demo.hands[side]
        w = np.ones(21)
        w[TIP_SLOTS] = w_tip
        prev = None
        for t in range(len(plan)):
            kp = h.joints_m[t, MANO_INDICES].copy()
            _, R = quat_apply(quat[t], np.zeros(3))
            for s in TIP_SLOTS:
                local = R.T @ (kp[s] - pos[t])
                c, n, dist = closest_on_box(local, half)
                if dist < contact:
                    tgt = pos[t] + R @ (c - n * squeeze)
                    shift = tgt - kp[s]
                    L = np.linalg.norm(shift)
                    if L > max_shift:
                        shift *= max_shift / L
                    kp[s] = kp[s] + shift
            Rw = wrist_target_rotation(h.mano_quat[t, 0], side)
            q = sv.solve(out[t] if prev is None else prev, kp, Rw, iters=30, kp_weights=w,
                         q_prev=prev, w_smooth=1e-3 if prev is not None else 0.0)
            out[t] = q
            prev = q
    return smooth_plan(model, out, list(solvers), solvers, cfg.get("smooth_sigma", 1.0))
