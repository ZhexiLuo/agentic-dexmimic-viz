"""Builds the time-parameterized plan (wrist trajectories + finger joint trajectories) from the task."""

import mujoco
import numpy as np
from scipy.interpolate import interp1d

from retarget import retarget
from wrist_servo import WristTrajectory

PARAMS = {
    "control_dt_s": 1 / 60,
    "kc_t": 1.0,          # proportional correction on observed wrist position error
    "kc_r": 0.5,          # proportional correction on observed wrist orientation error
    "lead_s": 0.0,        # time lead of the wrist reference
    "finger_lead_s": 0.1,
    "squeeze_rad": 0.0,   # extra flexion added to finger joints while the human fingertip touches the object
    "contact_dist_m": 0.02,
    "depth_m": 0.01,      # how far finger pads are commanded into the reference object surface while in contact
    "smooth": 3,
    "wrist_sigma": 2.0,   # Gaussian smoothing (frames) of the IK wrist trajectory
    "ff_acc": 1.0,
    "grip_offset": [0.0, 0.0, 0.0],  # extra world wrist offset while gripping
    "grip_dz": 0.0,       # extra world-z wrist offset while gripping
    "pad3d": True,
    "margin_m": 0.002,
    "w_col": 10.0,
    "contact_mode": "squeeze",
    "obj_shift_max_m": 0.02,
    "ramp_s": 0.25,       # pad depth ramps in over this time at the start
    "k_obj": 0.8,         # wrist follows the observed object offset (actual - reference) while gripping
    "contact_w": 5.0,     # weight of the contact rows relative to keypoint rows
}

FLEX_SUFFIX = ("_MCP_FE", "_PIP", "_DIP", "_IP")


def subtree_mass_inertia(model, body):
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    mass = model.body_subtreemass[body]
    # carriage rotational inertia dominates; add the hand's inertia approximately
    inertia = float(model.body_inertia[body].mean())
    for b in range(model.nbody):
        p = b
        while p and p != body:
            p = model.body_parentid[p]
        if p == body and b != body:
            r = d.xipos[b] - d.xpos[body]
            inertia += model.body_mass[b] * (r @ r) * 2 / 3 + float(model.body_inertia[b].mean())
    return float(mass), float(inertia)


def contact_mask(task, side, dist):
    """(T,5) human fingertip within `dist` of the object surface (uses the object collision mesh vertices)."""
    from scipy.spatial.transform import Rotation as R
    from retarget import human_keypoints, TIP_IDX
    m = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    pts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == m.body("object_target").id and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            rg = R.from_quat(m.geom_quat[g], scalar_first=True)
            pts.append(rg.apply(v) + m.geom_pos[g])
    pts = np.concatenate(pts)
    p, q = task.demo.part_pose(task.demo.part_order[0])
    kp = human_keypoints(task, side)[:, TIP_IDX]
    out = np.zeros((len(p), 5), bool)
    for t in range(len(p)):
        W = R.from_quat(q[t], scalar_first=True).apply(pts) + p[t]
        dd = np.linalg.norm(kp[t][:, None] - W[None], axis=-1).min(1)
        out[t] = dd < dist
    return out


def build_plan(task, params):
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    times = np.asarray(task.demo.time_s, float)
    ik = retarget(task, model, depth=params["depth_m"], wc=params["contact_w"], contact_dist=params["contact_dist_m"], smooth=params["smooth"], ramp_s=params["ramp_s"], mode=params["contact_mode"],
                 margin=params["margin_m"], wcol=params["w_col"], pad3d=params["pad3d"])
    hands = {}
    finger_order = ("thumb", "index", "middle", "ring", "pinky")
    for side, r in ik.items():
        F = r["fingers"].copy()
        if params.get("squeeze_rad", 0) > 0:
            mask = contact_mask(task, side, params["contact_dist_m"]).astype(float)
            # smooth the mask in time (~0.2 s)
            k = np.ones(7) / 7
            mask = np.stack([np.convolve(np.pad(mask[:, i], 3, mode="edge"), k, "valid") for i in range(5)], 1)
            for j, n in enumerate(r["names"]):
                finger = n.split("_")[1]
                if n.endswith(FLEX_SUFFIX) and finger in finger_order:
                    F[:, j] += params["squeeze_rad"] * mask[:, finger_order.index(finger)]
        body = model.body(f"{side}_wrist_carriage").id
        mass, inertia = subtree_mass_inertia(model, body)
        hands[side] = {"traj": WristTrajectory(times, r["wrist"], params["wrist_sigma"]), "wrist0": r["wrist"][0],
                       "fingers": interp1d(times, F, axis=0, bounds_error=False, fill_value=(F[0], F[-1])),
                       "names": r["names"], "mass": mass, "inertia": inertia, "ik_err": r["err"]}
        C = r["contacts"]
        grip = np.zeros(len(times)) if C is None else np.clip(C[:, 0] * C[:, 1:].max(1) * 2.0, 0, 1)
        hands[side]["grip"] = interp1d(times, grip, bounds_error=False, fill_value=(grip[0], grip[-1]))
    op, oq = task.demo.part_pose(task.demo.part_order[0])
    obj = interp1d(times, np.asarray(op, float), axis=0, bounds_error=False, fill_value=(op[0], op[-1]))
    return {"hands": hands, "T": float(times[-1]), "object_pos": obj}
