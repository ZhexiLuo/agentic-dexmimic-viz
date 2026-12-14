"""Human fingertip-pad contacts with the object, from the reference MANO mesh and the object meshes."""
import numpy as np
import trimesh
from scipy.spatial import cKDTree
import mujoco
from scipy.spatial.transform import Rotation as R

PAD_VERTICES = (766, 327, 442, 578, 694)   # MANO pad vertices, thumb..pinky (bench correspondence)


def part_meshes(model):
    out = {}
    for part, geom in (("bottom", "bottom_visual"), ("top", "top_visual")):
        g = model.geom(geom)
        mid = model.geom_dataid[g.id]
        v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
        # mesh vertices live in the (recentred) mesh frame: move them into the body frame with the geom pose
        v = R.from_quat(model.geom_quat[g.id][[1, 2, 3, 0]]).apply(v) + model.geom_pos[g.id]
        f = model.mesh_face[model.mesh_faceadr[mid]:model.mesh_faceadr[mid] + model.mesh_facenum[mid]]
        out[part] = trimesh.Trimesh(v.copy(), f.copy(), process=False)
    return out


def human_contacts(model, demo, sides, radius=0.015):
    """side -> dict(part (T,5) int: -1 none / 0 bottom / 1 top, local point (T,5,3), local normal (T,5,3), dist)."""
    meshes = part_meshes(model)
    poses = {p: demo.part_pose(p) for p in ("bottom", "top")}
    T = len(demo.time_s)
    out = {}
    for side in sides:
        V = demo.hands[side].vertices_m[:, list(PAD_VERTICES)]
        part = -np.ones((T, 5), int)
        point = np.zeros((T, 5, 3)); normal = np.zeros((T, 5, 3)); dist = np.full((T, 5), np.inf)
        for pi, p in enumerate(("bottom", "top")):
            pos, quat = poses[p]
            rot = R.from_quat(quat[:, [1, 2, 3, 0]])
            local = np.stack([rot[t].inv().apply(V[t] - pos[t]) for t in range(T)])
            pts, tri = trimesh.sample.sample_surface_even(meshes[p], 150000, seed=0)
            dd, idx = cKDTree(pts).query(local.reshape(-1, 3))
            dd = dd.reshape(T, 5); cp = pts[idx].reshape(T, 5, 3)
            nrm = meshes[p].face_normals[tri[idx]].reshape(T, 5, 3)
            better = (dd < dist) & (dd < radius)
            part[better] = pi; dist = np.where(better, dd, dist)
            point[better] = cp[better]; normal[better] = nrm[better]
        out[side] = dict(part=part, point=point, normal=normal, dist=dist)
    return out
