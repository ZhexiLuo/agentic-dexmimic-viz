"""Offline plan: keypoint IK of both hands + demo-derived contact gating and squeeze directions.

Output (npz, one row per 30 Hz demo frame):
  {side}_wrist (T,7) world pose of the wrist carriage, {side}_fingers (T,22),
  {side}_contact (T,) smoothed 0..1 grasp gate, {side}_tipcontact (T,5) per-finger gate,
  {side}_push (T,3) unit world direction from the palm toward the object (squeeze direction).
"""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import uniform_filter1d, maximum_filter1d

import ik

TIP_MANO = (16, 17, 18, 19, 20)  # thumb, index, middle, ring, little tips in MANO order


def mesh_points(model, body_name):
    """Dense object surface points (visual + collision mesh vertices) in the body frame."""
    b = model.body(body_name).id
    pts = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != b or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = model.geom_dataid[g]
        v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
        Rg = np.zeros(9)
        mujoco.mju_quat2Mat(Rg, model.geom_quat[g])
        pts.append(v @ Rg.reshape(3, 3).T + model.geom_pos[g])
    return np.concatenate(pts)


def object_world_points(model, arrays, parts=("bottom", "top")):
    pos, quat = np.asarray(arrays["part_pos_m"]), np.asarray(arrays["part_quat_wxyz"])
    local = [mesh_points(model, f"object_{p}") for p in parts]
    sub = [l[np.linspace(0, len(l) - 1, min(len(l), 4000)).astype(int)] for l in local]

    def at(t):
        out = []
        for k, l in enumerate(sub):
            out.append(R.from_quat(quat[t, k], scalar_first=True).apply(l) + pos[t, k])
        return out
    return at


def build_plan(model, arrays, semantics, contact_dist=0.02, smooth_frames=9):
    plan = {}
    T = len(arrays["time_s"])
    at = object_world_points(model, arrays)
    for side in ("left", "right"):
        W, F, K, err = ik.retarget(model, arrays, side, semantics["hands"][side]["fingers"]["joints"])
        plan[f"{side}_wrist"], plan[f"{side}_fingers"], plan[f"{side}_ik_err"] = W, F, err
        J = np.asarray(arrays[f"{side}_joints_m"])
        V = np.asarray(arrays[f"{side}_vertices_m"])
        tipd = np.zeros((T, 5))
        handd = np.zeros(T)
        push = np.zeros((T, 3))
        part = np.zeros((T, 2))
        for t in range(T):
            bot, top = at(t)
            allp = np.concatenate([bot, top])
            tips = J[t, list(TIP_MANO)]
            dd = np.linalg.norm(tips[:, None] - allp[None], axis=-1)
            tipd[t] = dd.min(1)
            vv = V[t, ::8]
            dv = np.linalg.norm(vv[:, None] - allp[None], axis=-1).min(1)
            handd[t] = dv.min()
            # which part the near vertices touch
            db = np.linalg.norm(vv[:, None] - bot[None], axis=-1).min(1)
            dt = np.linalg.norm(vv[:, None] - top[None], axis=-1).min(1)
            part[t] = [(db < contact_dist).sum(), (dt < contact_dist).sum()]
            near = vv[dv < 0.03]
            palm = J[t, [0, 1, 4, 10, 7]].mean(0)  # wrist + finger MCPs
            if len(near):
                c = allp[np.argsort(np.linalg.norm(allp - near.mean(0), axis=1))[:200]].mean(0)
                dirv = allp.mean(0) - palm
            else:
                dirv = allp.mean(0) - palm
            push[t] = dirv / (np.linalg.norm(dirv) + 1e-9)
        tip_gate = (tipd < contact_dist).astype(float)
        gate = ((tip_gate.sum(1) >= 2) & (handd < 0.01)).astype(float)
        # dilate slightly so the grasp is formed before the human motion starts, then smooth
        gate = maximum_filter1d(gate, size=5)
        gate = uniform_filter1d(gate, size=smooth_frames)
        tip_gate = uniform_filter1d(maximum_filter1d(tip_gate, size=5, axis=0), size=(smooth_frames), axis=0)
        push = uniform_filter1d(push, size=15, axis=0)
        push /= np.linalg.norm(push, axis=1, keepdims=True) + 1e-9
        plan[f"{side}_contact"], plan[f"{side}_tipcontact"] = gate, tip_gate
        plan[f"{side}_push"], plan[f"{side}_tipdist"], plan[f"{side}_handdist"] = push, tipd, handd
        plan[f"{side}_part"] = part
    plan["time_s"] = np.asarray(arrays["time_s"])
    return plan


if __name__ == "__main__":
    import sys
    import h2r_io
    task = h2r_io.load_task(sys.argv[1])
    model = mujoco.MjModel.from_xml_path(str(task.path / "scene.xml"))
    plan = build_plan(model, task.demo.arrays, task.robot.semantics)
    np.savez(sys.argv[2], **plan)
    for s in ("left", "right"):
        g = plan[f"{s}_contact"]
        print(s, "grasp frames", int((g > 0.5).sum()), "of", len(g))
