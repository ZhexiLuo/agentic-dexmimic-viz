"""Contact squeeze: where the human fingertip touches the object in the reference, flex that robot finger a bit
further than the kinematic IK solution, so that the position servo presses it into the object and produces grip.

Contact is detected geometrically on the reference: distance from the human fingertip keypoint to the object's
collision-mesh vertices placed at the reference object pose. The offset is ramped and smoothed in time.
"""

import pathlib

import numpy as np
import mujoco

FLEX = {  # joint suffix -> flexion squeeze (rad) at gain 1
    "thumb": {"CMC_FE": 0.10, "MCP_FE": 0.15, "IP": 0.25},
    "index": {"MCP_FE": 0.15, "PIP": 0.25, "DIP": 0.2},
    "middle": {"MCP_FE": 0.15, "PIP": 0.25, "DIP": 0.2},
    "ring": {"MCP_FE": 0.15, "PIP": 0.25, "DIP": 0.2},
    "pinky": {"MCP_FE": 0.15, "PIP": 0.25, "DIP": 0.2},
}
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
TIPS = (4, 8, 12, 16, 20)


def object_vertices(model):
    """Collision-mesh vertices of each object part, in the part body frame."""
    parts = {}
    for g in range(model.ngeom):
        b = model.geom_bodyid[g]
        name = model.body(b).name
        if not name.startswith("object_") or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
            continue
        m = model.geom_dataid[g]
        v = model.mesh_vert[model.mesh_vertadr[m]:model.mesh_vertadr[m] + model.mesh_vertnum[m]]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, model.geom_quat[g])
        parts.setdefault(name, []).append(v @ R.reshape(3, 3).T + model.geom_pos[g])
    return {k: np.concatenate(v) for k, v in parts.items()}


def contact_distances(model, ref):
    verts = object_vertices(model)
    order = ["object_bottom", "object_top"]
    T = len(ref["time_s"])
    out = {}
    for s in ("left", "right"):
        tips = ref[f"hand_{s}_keypoints_m"][:, TIPS]
        d = np.full((T, 5), np.inf)
        for i, part in enumerate(order):
            for t in range(T):
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, ref["poses"][t, i, 3:])
                pts = verts[part] @ R.reshape(3, 3).T + ref["poses"][t, i, :3]
                dd = np.linalg.norm(tips[t][:, None] - pts[None], axis=-1).min(1)
                d[t] = np.minimum(d[t], dd)
        out[s] = d
    return out


def add_squeeze(task_dir, plan_in, ref_path, plan_out, gain=1.0, on_m=0.015, off_m=0.03, smooth=5):
    task_dir = pathlib.Path(task_dir)
    model = mujoco.MjModel.from_xml_path(str(task_dir / "scene.xml"))
    ref = np.load(ref_path)
    pl = dict(np.load(plan_in))
    dist = contact_distances(model, ref)
    T = len(ref["time_s"])
    for s in ("left", "right"):
        fj = [model.joint(j).name for j in range(model.njnt)
              if model.joint(j).name.startswith(s + "_") and model.joint(j).name != f"{s}_wrist_joint"]
        sq = np.zeros((T, len(fj)))
        for fi, finger in enumerate(FINGERS):
            d = dist[s][:, fi]
            w = np.clip((off_m - d) / (off_m - on_m), 0, 1)
            k = np.ones(smooth) / smooth
            w = np.convolve(np.pad(w, (smooth // 2, smooth // 2), mode="edge"), k, mode="valid")[:T]
            for suffix, amount in FLEX[finger].items():
                name = f"{s}_{finger}_{suffix}"
                if name in fj:
                    sq[:, fj.index(name)] = gain * amount * w
        pl[f"squeeze_{s}"] = sq
        pl[f"contact_dist_{s}"] = dist[s]
    np.savez(plan_out, **pl)


def add_pinch(plan_in, ref_path, plan_out, depth_m=0.01, on_m=0.02, off_m=0.035, smooth=9, both_only=True):
    """Bimanual pinch: while both human hands touch the object, shift each wrist target towards the object's
    reference centre (surface-mean of the bottom part) by depth_m, so the wrist pose servos squeeze the object
    between the hands. Requires the plan file to carry contact_dist_<side> (from add_squeeze)."""
    pl = dict(np.load(plan_in))
    ref = np.load(ref_path)
    T = len(ref["time_s"])
    k = np.ones(smooth) / smooth
    w = {}
    for s in ("left", "right"):
        d = pl[f"contact_dist_{s}"].min(1)
        ws = np.clip((off_m - d) / (off_m - on_m), 0, 1)
        w[s] = ws
    both = np.minimum(w["left"], w["right"]) if both_only else None
    offsets = {}
    for s in ("left", "right"):
        ws = both if both_only else w[s]
        ws = np.convolve(np.pad(ws, (smooth // 2, smooth // 2), mode="edge"), k, mode="valid")[:T]
        offsets[s] = ws
    pl["pinch_weight_left"], pl["pinch_weight_right"] = offsets["left"], offsets["right"]
    pl["pinch_depth_m"] = np.array(depth_m)
    pl["pinch_centre"] = ref["poses"][:, 0, :3]
    np.savez(plan_out, **pl)
