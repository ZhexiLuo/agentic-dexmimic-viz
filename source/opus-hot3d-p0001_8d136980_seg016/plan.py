"""Offline plan: contact-aware keypoint IK of both hands over the whole reference. Returns arrays for the controller."""

import sys
from pathlib import Path

import numpy as np
import mujoco
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

import h2r_io
from retarget import HandModel, reference_keypoints, FINGERTIP_INDICES, FINGERS

# Signed axis permutation of the bench correspondence: columns are MANO wrist axes in the wrist frame.
MANO_AXES = {"right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
             "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)}
# MANO pad vertices and robot pad points (fingertip body frame) of the bench correspondence, thumb..pinky.
MANO_PAD_VERTICES = (766, 327, 442, 578, 694)
ROBOT_PAD = {"thumb": (0.001396, 0.0, 0.000319)}
DEFAULT_PAD = (0.003567, 0.0, -0.001245)

DEFAULTS = dict(contact_on=0.015, contact_full=0.006, pad_weight=3.0, depth=0.003, contact_weight=3.0, margin=0.002,
                skip_distal=True, final_iters=30, thumb_rules=())
# thumb_rules: [side, first_frame, last_frame, outward_offset_m]: in those frames the thumb's distal links are not
# allowed to penetrate and its pad goal is moved outward by the offset (balances the pinch against the fingers).


def wrist_init(demo, side, f):
    h = demo.hands[side]
    Rm = R.from_quat(np.asarray(h.mano_quat)[f, 0], scalar_first=True).as_matrix()
    Rw = Rm @ MANO_AXES[side].T
    return np.concatenate([np.asarray(h.mano_trans)[f], R.from_matrix(Rw).as_quat(scalar_first=True)])


def object_surface(model):
    """Visual mesh vertices of the target object in its body frame."""
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "target_visual")
    mid = int(model.geom_dataid[gid])
    a, n = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
    V = model.mesh_vert[a:a + n].astype(float)
    Rg = R.from_quat(model.geom_quat[gid], scalar_first=True)
    return Rg.apply(V) + model.geom_pos[gid]


def ray_exit(V, a, b, radius=0.004):
    """Farthest surface point along the ray a->b (beyond a) within radius of the ray, or None."""
    u = b - a
    n = np.linalg.norm(u)
    if n < 1e-6:
        return None
    u /= n
    rel = V - a
    t = rel @ u
    perp = np.linalg.norm(rel - t[:, None] * u, axis=1)
    ok = (perp < radius) & (t > 0)
    if not ok.any():
        return None
    return V[np.flatnonzero(ok)[np.argmax(t[ok])]]


def contact_weights(demo, side, pos, quat, V, cfg):
    """(T,5) contact strength in [0,1] per finger, and the surface goal points (T,5,3).

    With cfg["opposition"] (True, or a list of [side, first_frame, last_frame]), a contacting pad's goal is where the ray from the opposing digits (thumb <-> fingers)
    through that pad leaves the object surface, so penetrating human data still yields an opposed grasp.
    """
    tree = cKDTree(V)
    VV = np.asarray(demo.hands[side].vertices_m)
    T = len(pos)
    w, goals = np.zeros((T, 5)), np.zeros((T, 5, 3))
    centroid = V.mean(0)
    for f in range(T):
        rot = R.from_quat(quat[f], scalar_first=True)
        pads_local = rot.inv().apply(VV[f][list(MANO_PAD_VERTICES)] - pos[f])
        dist, idx = tree.query(pads_local)
        surf = V[idx].copy()
        w[f] = np.clip((cfg["contact_on"] - dist) / (cfg["contact_on"] - cfg["contact_full"]), 0, 1)
        opp = cfg.get("opposition")
        if isinstance(opp, (list, tuple)):  # noqa: SIM102
            opp = any(r[0] == side and r[1] <= f <= r[2] for r in opp)
        if opp and w[f, 0] > 0 and w[f, 1:].sum() > 0:
            fingers = pads_local[1:][w[f, 1:] > 0].mean(0)
            e = ray_exit(V, fingers, pads_local[0])
            if e is not None:
                surf[0] = e
                # approach rule: lift the thumb goal outward along the opposition line near the grasp start
                for r in (cfg.get("approach") or []):
                    if r[0] == side and r[1] <= f <= r[2] and r[3] > 0:
                        u = surf[0] - fingers
                        surf[0] = surf[0] + r[3] * u / (np.linalg.norm(u) + 1e-9)
            for k in range(1, 5):
                if w[f, k] > 0:
                    e = ray_exit(V, pads_local[0], pads_local[k])
                    if e is not None:
                        surf[k] = e
        inward = centroid - surf
        inward /= np.linalg.norm(inward, axis=1, keepdims=True)
        depth = cfg.get("opp_depth", cfg["depth"]) if opp else cfg["depth"]
        goals[f] = rot.apply(surf + depth * inward) + pos[f]
    return w, goals


def plan(task_dir, verbose=True, **overrides):
    cfg = dict(DEFAULTS, **overrides)
    task = h2r_io.load_task(task_dir)
    demo = task.demo
    hm = HandModel(task.scene_xml, task.robot.semantics)
    m = hm.model
    pos, quat = demo.part_pose(demo.part_order[0])
    V = object_surface(m)
    T = len(demo.time_s)
    out = {}
    for side in task.hand_sides:
        ref = reference_keypoints(demo, side)
        s = hm.sides[side]
        near, goals = contact_weights(demo, side, pos, quat, V, cfg)
        tip_body = [m.body(f"{side}_{fn}_fingertip").id for fn in FINGERS]
        pads = [np.array(ROBOT_PAD.get(fn, DEFAULT_PAD)) for fn in FINGERS]
        distal = {k: [m.body(f"{side}_{fn}_{b}").id for b in ("DP", "elastomer", "fingertip")
                      if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_{fn}_{b}") >= 0]
                  for k, fn in enumerate(FINGERS)}
        wrists, fingers, errs = np.zeros((T, 7)), np.zeros((T, 22)), np.zeros((T, 21))
        init_f = np.clip(0.2 * np.ones(22), s["lo"], s["hi"])
        hm.set_hand(side, wrist_init(demo, side, 0), init_f)
        for f in range(T):
            hm.set_object(np.concatenate([pos[f], quat[f]]))
            hm.solve(side, ref[f], iters=80 if f == 0 else 30)
            opp = cfg.get("opposition")
            in_opp = any(r[0] == side and r[1] <= f <= r[2] for r in opp) if isinstance(opp, (list, tuple)) else bool(opp)
            pw_f = cfg.get("opp_pad_weight", cfg["pad_weight"]) if in_opp else cfg["pad_weight"]
            pts = [(tip_body[k], pads[k], goals[f, k], pw_f * near[f, k]) for k in range(5) if near[f, k] > 0]
            rule = [r for r in cfg["thumb_rules"] if r[0] == side and r[1] <= f <= r[2]]
            skip = [b for k in range(5) if near[f, k] > 0 and not (rule and k == 0) for b in distal[k]] \
                if cfg["skip_distal"] else []
            if rule and near[f, 0] > 0:
                g = goals[f, 0]
                out_dir = g - (pos[f] + R.from_quat(quat[f], scalar_first=True).apply(V.mean(0)))
                out_dir /= np.linalg.norm(out_dir)
                pts = [(b, o, (g + rule[0][3] * out_dir) if b == tip_body[0] else gl, w) for b, o, gl, w in pts]
            cw_f = cfg.get("rule_contact_weight", cfg["contact_weight"]) if rule else cfg["contact_weight"]
            e = hm.solve(side, ref[f], iters=cfg["final_iters"] * (2 if rule else 1), contact_weight=cw_f, contact_margin=cfg["margin"],
                         points=pts, skip=skip)
            wrists[f], fingers[f] = hm.get_hand(side)
            errs[f] = e
        if verbose:
            print(side, "keypoint mean max %.4f" % errs.mean(1).max(),
                  "tip mean max %.4f" % errs[:, FINGERTIP_INDICES].mean(1).max(), "avg %.4f" % errs.mean())
        out[f"{side}_wrist"], out[f"{side}_fingers"], out[f"{side}_err"] = wrists, fingers, errs
        out[f"{side}_near"] = near
    return out


if __name__ == "__main__":
    import json
    res = plan(sys.argv[1], **(json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}))
    np.savez(Path(sys.argv[2]), **res)
