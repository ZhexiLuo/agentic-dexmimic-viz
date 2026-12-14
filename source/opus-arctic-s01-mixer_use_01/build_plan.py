"""Build the replay plan: keypoint IK (retarget.py) + human-contact-gated finger squeeze offsets."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy.spatial import cKDTree

import h2r_io
from retarget import retarget, retarget_ls, quat_to_mat

FINGER_TIP_VERTS = {"thumb": 766, "index": 327, "middle": 442, "ring": 578, "pinky": 694}
FLEX_JOINTS = {
    "thumb": ["thumb_CMC_FE", "thumb_MCP_FE", "thumb_IP"],
    "index": ["index_MCP_FE", "index_PIP", "index_DIP"],
    "middle": ["middle_MCP_FE", "middle_PIP", "middle_DIP"],
    "ring": ["ring_MCP_FE", "ring_PIP", "ring_DIP"],
    "pinky": ["pinky_MCP_FE", "pinky_PIP", "pinky_DIP"],
}


def contact_gates(task, contact_m=0.012, smooth_frames=6):
    """Per side and finger: gate in [0,1] when the human fingertip is near either object part."""
    demo, A = task.demo, task.demo.arrays
    scene_dir = Path(task.scene_xml).parent
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    trees = {}
    for part, body in demo.objects["bottom"].parts.items():
        pts = []
        bid = model.body(body).id
        for g in range(model.ngeom):
            if model.geom_bodyid[g] == bid and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and model.geom_contype[g]:
                mid = model.geom_dataid[g]
                v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
                R = quat_to_mat(model.geom_quat[g])
                pts.append(v @ R.T + model.geom_pos[g])
        trees[part] = cKDTree(np.concatenate(pts))
    gates = {}
    kernel = np.ones(smooth_frames) / smooth_frames
    for side in task.hand_sides:
        V = A[f"{side}_vertices_m"]
        out = {}
        for finger, vid in FINGER_TIP_VERTS.items():
            p = V[:, vid]
            dmin = np.full(len(p), np.inf)
            for part, tree in trees.items():
                pos, quat = demo.part_pose(part)
                local = np.einsum("tji,tj->ti", np.stack([quat_to_mat(q) for q in quat]), p - pos)
                dmin = np.minimum(dmin, tree.query(local)[0])
            g = (dmin < contact_m).astype(float)
            # dilate then smooth
            g = np.convolve(g, np.ones(5), mode="same") > 0
            out[finger] = np.clip(np.convolve(g.astype(float), kernel, mode="same"), 0, 1)
        gates[side] = out
    return gates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--squeeze", type=float, default=0.25)
    ap.add_argument("--ik", default="ls", choices=["ls", "gn"])
    ap.add_argument("--tip-w", type=float, default=15.0)
    ap.add_argument("--pen-w", type=float, default=30.0)
    args = ap.parse_args()
    task = h2r_io.load_task(args.task)
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    names = list(task.robot.semantics["joint_names"])
    if args.ik == "ls":
        res = retarget_ls(model, names, task.demo, task.hand_sides, tip_w=args.tip_w, pen_w=args.pen_w)
    else:
        res = retarget(model, names, task.demo.arrays, task.hand_sides)
    gates = contact_gates(task)
    save = {"time_s": np.asarray(task.demo.time_s), "sides": np.array(task.hand_sides)}
    save["obj_pos"], save["obj_quat"] = (np.asarray(a) for a in task.demo.part_pose("bottom"))
    for s, r in res.items():
        cmd = r["fingers"].copy()
        fnames = r["finger_names"]
        for finger, joints in FLEX_JOINTS.items():
            for j in joints:
                k = fnames.index(f"{s}_{j}")
                cmd[:, k] += args.squeeze * gates[s][finger]
        for k in ("wrist_pos", "wrist_quat", "fingers", "kp_err", "tip_err"):
            save[f"{s}_{k}"] = r[k]
        save[f"{s}_fingers_cmd"] = cmd
        save[f"{s}_finger_names"] = np.array(fnames)
        for finger in FLEX_JOINTS:
            save[f"{s}_gate_{finger}"] = gates[s][finger]
        print(s, "IK keypoint err mean/max", r["kp_err"].mean(), r["kp_err"].max(),
              "tip mean/max", r["tip_err"].mean(), r["tip_err"].max())
    save.update(squeeze_geometry(task, save))
    np.savez(args.output, **save)
    print("sha256", hashlib.sha256(Path(args.output).read_bytes()).hexdigest())



def squeeze_geometry(task, plan, gate_dilate=8, smooth=9):
    """Per hand: unit direction from the planned wrist to the object's reference centroid and a hand-level gate."""
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    demo = task.demo
    centroid = {}
    for part, body in demo.objects["bottom"].parts.items():
        bid = model.body(body).id
        pts = []
        for g in range(model.ngeom):
            if model.geom_bodyid[g] == bid and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and model.geom_contype[g]:
                mid = model.geom_dataid[g]
                pts.append(model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]])
        centroid[part] = np.concatenate(pts).mean(0)
    out = {}
    for side in task.hand_sides:
        # part touched most by this hand's fingers decides the target point; use both-part centroid average
        cw = []
        for part in centroid:
            pos, quat = demo.part_pose(part)
            cw.append(np.stack([quat_to_mat(q) @ centroid[part] + p for p, q in zip(pos, quat)]))
        c = np.mean(cw, axis=0)
        wrist = plan[f"{side}_wrist_pos"]
        v = c - wrist
        dirs = v / np.linalg.norm(v, axis=1, keepdims=True)
        g = np.max(np.stack([plan[f"{side}_gate_{f}"] for f in FLEX_JOINTS]), axis=0) > 0.5
        g = np.convolve(g.astype(float), np.ones(gate_dilate), mode="same") > 0
        g = np.clip(np.convolve(g.astype(float), np.ones(smooth) / smooth, mode="same"), 0, 1)
        out[f"{side}_squeeze_dir"] = dirs
        out[f"{side}_hand_gate"] = g
    return out


if __name__ == "__main__":
    main()
