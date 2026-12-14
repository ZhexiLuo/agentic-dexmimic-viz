"""Wrist pressing schedule: per frame, a unit direction from each wrist toward the notebook centre and a weight in
[0, 1] that is high while the planned hand is (nearly) touching the object. The controller adds
`press_n * weight * direction` to the wrist servo's force feed-forward, so the two hands squeeze the object between
them with the strong wrist servos instead of relying on the weak finger servos alone.
"""
import numpy as np
import mujoco
from scipy.ndimage import uniform_filter1d
from scipy.spatial.transform import Rotation as R

from retarget import HandModel


def object_center_local(model):
    """Centre of the bottom part's collision geometry AABB in its body frame."""
    bid = model.body("object_bottom").id
    vs = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == bid and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and model.geom_contype[g]:
            mid = model.geom_dataid[g]
            v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
            vs.append(R.from_quat(model.geom_quat[g][[1, 2, 3, 0]]).apply(v) + model.geom_pos[g])
    v = np.concatenate(vs)
    return 0.5 * (v.min(0) + v.max(0))


def press_schedule(model, plan, part_poses, hinge, sides, near_m=0.01, far_m=0.03, smooth=7):
    data = mujoco.MjData(model)
    obj = [g for g in range(model.ngeom) if model.body(model.geom_bodyid[g]).name.startswith("object")
           and model.geom_contype[g]]
    geoms = {s: [g for g in range(model.ngeom) if model.body(model.geom_bodyid[g]).name.startswith(s + "_")
                 and model.geom_contype[g]] for s in sides}
    hands = {s: HandModel(model, s) for s in sides}
    pos, quat = part_poses["bottom"]
    center_local = object_center_local(model)
    T = len(pos)
    out = {}
    fromto = np.zeros(6)
    weights = {s: np.zeros(T) for s in sides}
    dirs = {s: np.zeros((T, 3)) for s in sides}
    for t in range(T):
        data.qpos[0:3], data.qpos[3:7], data.qpos[7] = pos[t], quat[t], hinge[t]
        for s in sides:
            h = hands[s]
            data.qpos[h.qadr:h.qadr + 7] = plan[f"{s}_wrist"][t]
            data.qpos[h.finger_q] = plan[f"{s}_fingers"][t]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_collision(model, data)  # not needed for distances, keeps data consistent
        center = R.from_quat(quat[t, [1, 2, 3, 0]]).apply(center_local) + pos[t]
        for s in sides:
            best = far_m
            for g in geoms[s]:
                for o in obj:
                    best = min(best, mujoco.mj_geomDistance(model, data, g, o, far_m, fromto))
            weights[s][t] = np.clip((far_m - best) / (far_m - near_m), 0, 1)
            v = center - data.xpos[hands[s].bodies[0]]
            dirs[s][t] = v / (np.linalg.norm(v) + 1e-9)
    for s in sides:
        out[f"{s}_press_w"] = uniform_filter1d(weights[s], smooth, mode="nearest")
        out[f"{s}_press_dir"] = dirs[s]
    return out
