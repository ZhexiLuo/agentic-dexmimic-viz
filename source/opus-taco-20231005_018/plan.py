"""Contact-aware keypoint IK (the plan generator).

Extends the per-frame keypoint IK of ik.py with two physics-motivated terms evaluated on the task's own collision
geometry at the *reference* object pose of each frame:
  * fingers whose human fingertip touches the object (within `contact_dist`) get a residual pulling the signed
    distance of their distal-phalanx collision geoms to `-depth` (slightly inside the object), so the position
    servos produce a squeezing grasp force;
  * every other hand collision geom is penalised for penetrating the object (beyond `allow`).
"""

import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

import ik

FINGER_DP = {"thumb": "thumb_DP", "index": "index_DP", "middle": "middle_DP", "ring": "ring_DP", "pinky": "pinky_DP"}
HUMAN_TIP = {"thumb": 16, "index": 17, "middle": 18, "ring": 19, "pinky": 20}


def collision_geoms(m, body_ids):
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] in body_ids and (m.geom_contype[g] or m.geom_conaffinity[g])]


def subtree(m, root):
    out = []
    for b in range(m.nbody):
        p = b
        while p and p != root:
            p = m.body_parentid[p]
        if p == root and b != 0:
            out.append(b)
    return set(out)


def object_points(m, body):
    pts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == body and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            pts.append(R.from_quat(m.geom_quat[g], scalar_first=True).apply(v) + m.geom_pos[g])
    return np.concatenate(pts)


def human_contacts(m, demo, side, obj_names, contact_dist, dilate=2):
    """(T, 5) bool: human fingertip within contact_dist of any object; and (T,) object index of nearest object."""
    J = demo.hands[side].joints_m
    T = len(J)
    best = np.full((T, 5), np.inf); which = np.zeros((T, 5), int)
    for k, name in enumerate(obj_names):
        pts = object_points(m, m.body(f"object_{name}").id)
        pos, q = demo.part_pose(name)
        for t in range(T):
            local = R.from_quat(q[t], scalar_first=True).inv().apply(J[t, list(HUMAN_TIP.values())] - pos[t])
            dd, _ = cKDTree(pts).query(local) if t == 0 or True else None
            upd = dd < best[t]
            best[t][upd] = dd[upd]; which[t][upd] = k
    flag = best < contact_dist
    if dilate:
        f2 = flag.copy()
        for s in range(1, dilate + 1):
            f2[s:] |= flag[:-s]; f2[:-s] |= flag[s:]
        flag = f2
    return flag, which, best


class ContactIK:
    def __init__(self, m, side, obj_names):
        self.m, self.side = m, side
        self.hm = ik.HandModel(m, side)
        self.d = self.hm.d
        root = m.body(f"{side}_wrist_carriage").id
        hand_bodies = subtree(m, root) | {root}
        self.hand_geoms = collision_geoms(m, hand_bodies)
        self.dp_geoms = {f: collision_geoms(m, {m.body(f"{side}_{b}").id}) for f, b in FINGER_DP.items()}
        self.obj_geoms = {n: collision_geoms(m, {m.body(f"object_{n}").id}) for n in obj_names}
        self.obj_adr = {n: m.jnt_qposadr[m.joint(f"object_{n}_free").id] for n in obj_names}
        self.fromto = np.zeros(6)

    def set_objects(self, poses):
        for n, (p, q) in poses.items():
            a = self.obj_adr[n]
            self.d.qpos[a:a + 3] = p; self.d.qpos[a + 3:a + 7] = q

    def pair_dist(self, g1, geoms, distmax):
        m, d = self.m, self.d
        best = distmax
        c1, r1 = d.geom_xpos[g1], m.geom_rbound[g1]
        for g2 in geoms:
            if np.linalg.norm(d.geom_xpos[g2] - c1) - m.geom_rbound[g2] - r1 > best:
                continue
            dist = mujoco.mj_geomDistance(m, d, g1, g2, distmax, self.fromto)
            best = min(best, dist)
        return best


FINGER_KP = {"thumb": [1, 2, 3, 4], "index": [5, 6, 7, 8], "middle": [9, 10, 11, 12], "ring": [13, 14, 15, 16],
             "pinky": [17, 18, 19, 20]}


def refine_fingers(m, demo, side, obj_names, base, cfg, log=print):
    """Per-finger contact refinement on top of the plain keypoint IK `base` = (P, Q, F); wrist kept fixed."""
    P, Q, F0 = base
    cik = ContactIK(m, side, obj_names)
    hm = cik.hm
    J = demo.hands[side].joints_m[:, ik.MANO_IDX]
    T = len(J)
    flag, which, _ = human_contacts(m, demo, side, obj_names, cfg["contact_dist"])
    poses = {n: demo.part_pose(n) for n in obj_names}
    all_obj = [g for n in obj_names for g in cik.obj_geoms[n]]
    fj = {f: [i for i, n in enumerate(hm.fnames) if f"_{f}_" in n] for f in ik.FINGERS}
    fg = {f: [g for g in cik.hand_geoms if f"{side}_{f}_" in m.body(m.geom_bodyid[g]).name] for f in ik.FINGERS}
    F = F0.copy()
    table = [m.geom("table").id]
    rest = {}
    for n in obj_names:
        p0, q0 = poses[n]
        ang = (R.from_quat(q0, scalar_first=True) * R.from_quat(q0[0], scalar_first=True).inv()).magnitude()
        rest[n] = (np.abs(p0[:, 2] - p0[0, 2]) < cfg["rest_tol"]) & (ang < 0.05)
    for t in range(T):
        cik.set_objects({n: (poses[n][0][t], poses[n][1][t]) for n in obj_names})
        hm.set(P[t], Q[t], F[t])
        for fi, f in enumerate(ik.FINGERS):
            idx = fj[f]
            # skip fingers far from every object
            near = min(cik.pair_dist(g, all_obj, 0.03) for g in fg[f])
            contact = bool(flag[t, fi])
            if near >= 0.03 and not contact:
                continue
            dp = set(cik.dp_geoms[f])
            ogs = cik.obj_geoms[obj_names[which[t, fi]]]
            press = contact and cfg["table_press"] is not None and bool(rest[obj_names[which[t, fi]]][t]) \
                and obj_names[which[t, fi]] in cfg["press_objects"]
            x0 = F[t, idx].copy()
            prevx = F[t - 1, idx] if t > 0 else x0

            def resid(x):
                q = F[t].copy(); q[idx] = x
                kp = hm.keypoints(P[t], Q[t], q)
                r = [((kp[FINGER_KP[f]] - J[t, FINGER_KP[f]]) * np.array([1, 1, 1, cfg["tip_w"]])[:, None]).ravel(),
                     (x - prevx) * cfg["smooth_w"]]
                c = []
                if contact:
                    dmin = min(cik.pair_dist(g, ogs, 0.05) for g in dp)
                    c.append(cfg["contact_w"] * (dmin + cfg["depth"]))
                    if press:
                        dt_ = min(cik.pair_dist(g, table, 0.05) for g in dp)
                        c.append(cfg["table_w"] * (dt_ + cfg["table_press"]))
                for g in fg[f]:
                    if contact and g in dp:
                        continue
                    dd = cik.pair_dist(g, all_obj, 0.01)
                    c.append(cfg["pen_w"] * min(0.0, dd + cfg["allow"]))
                r.append(np.array(c))
                return np.concatenate(r)

            lo, hi = hm.lo[idx], hm.hi[idx]
            sol = least_squares(resid, np.clip(x0, lo + 1e-9, hi - 1e-9), bounds=(lo, hi), diff_step=1e-3,
                                max_nfev=cfg["max_nfev"])
            F[t, idx] = sol.x
    kp = np.stack([hm.keypoints(P[t], Q[t], F[t]) for t in range(T)])
    err = np.linalg.norm(kp - J, axis=-1)
    log(f"[contact-refine {side}] keypoint mean max {err.mean(1).max():.4f} tip mean max "
        f"{err[:, ik.TIP_IDX].mean(1).max():.4f}; contact frames per finger {flag.sum(0).tolist()}")
    return F, flag


DEFAULT_CFG = {"contact_dist": 0.02, "tip_w": 2.0, "rot_w": 0.02, "smooth_w": 0.003, "contact_w": 3.0,
               "depth": 0.004, "pen_w": 3.0, "allow": 0.002, "max_nfev": 40,
               "table_press": 0.003, "table_w": 10.0, "rest_tol": 0.003, "press_objects": ["tool"]}


def build_plan(task, out_path, cfg=None, log=print):
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    m = mujoco.MjModel.from_xml_path(str(task.path / "scene.xml"))
    names = list(task.demo.part_order)
    out = {}
    for side in task.hand_sides:
        P, Q, F, fn = ik.solve_sequence(m, task.demo, side, log=log)
        F2, flag = refine_fingers(m, task.demo, side, names, (P, Q, F), cfg, log)
        out.update({f"{side}_P": P, f"{side}_Q": Q, f"{side}_F": F2, f"{side}_F_free": F,
                    f"finger_names_{side}": np.array(fn), f"{side}_contact": flag})
    np.savez(out_path, **out)
    return out


def closing_directions(m, demo, side, obj_names, P, Q, F, flag, which, max_rad=0.6):
    """(T, 22) joint delta per metre of extra penetration for contact fingers (zero elsewhere).

    For each contacting finger, the minimum-norm joint step that decreases the signed distance between its distal
    collision geoms and the object by 1 m (linearised): -g / |g|^2 with g = d(dist)/dq. Scaled by the controller's
    virtual depth, this squeezes along the true contact normal (lateral pinch, wrap, ...).
    """
    cik = ContactIK(m, side, obj_names)
    hm = cik.hm
    poses = {n: demo.part_pose(n) for n in obj_names}
    fj = {f: [i for i, n in enumerate(hm.fnames) if f"_{f}_" in n] for f in ik.FINGERS}
    T = len(P)
    D = np.zeros_like(F)
    for t in range(T):
        cik.set_objects({n: (poses[n][0][t], poses[n][1][t]) for n in obj_names})
        for fi, f in enumerate(ik.FINGERS):
            if not flag[t, fi]:
                continue
            ogs = cik.obj_geoms[obj_names[which[t, fi]]]

            def dist(q):
                hm.set(P[t], Q[t], q)
                return min(cik.pair_dist(g, ogs, 0.05) for g in cik.dp_geoms[f])
            d0 = dist(F[t])
            if d0 > 0.03:
                continue
            g = np.zeros(len(fj[f]))
            for k, j in enumerate(fj[f]):
                q = F[t].copy(); h = 1e-3
                q[j] += h if q[j] + h <= hm.hi[j] else -h
                g[k] = (dist(q) - d0) / (q[j] - F[t, j])
            n2 = g @ g
            if n2 < 1e-6:
                continue
            step = -g / n2
            s = np.abs(step).max() * 0.01
            if s > max_rad:   # per-cm step larger than max -> scale down
                step *= max_rad / s
            D[t, fj[f]] = step
    return D


def cartesian_closing(m, demo, side, obj_names, P, Q, F, flag, which, rest_tol=0.003, max_rad=0.6, damp=1e-4):
    """(T, 22) joint delta per metre moving each contacting finger's closest point straight along the contact normal.

    The normal is the direction from the finger's closest point to the object's closest point (or the outward
    direction when penetrating).  While the object rests on the table the vertical component is removed, so the
    squeeze is a horizontal pinch that does not slide the fingertip over a thin object.
    """
    cik = ContactIK(m, side, obj_names)
    hm = cik.hm
    poses = {n: demo.part_pose(n) for n in obj_names}
    rest = {}
    for n in obj_names:
        p0, q0 = poses[n]
        ang = (R.from_quat(q0, scalar_first=True) * R.from_quat(q0[0], scalar_first=True).inv()).magnitude()
        rest[n] = (np.abs(p0[:, 2] - p0[0, 2]) < rest_tol) & (ang < 0.05)
    fj = {f: [i for i, n in enumerate(hm.fnames) if f"_{f}_" in n] for f in ik.FINGERS}
    D = np.zeros_like(F)
    ft = np.zeros(6)
    for t in range(len(P)):
        cik.set_objects({n: (poses[n][0][t], poses[n][1][t]) for n in obj_names})
        hm.set(P[t], Q[t], F[t])
        for fi, f in enumerate(ik.FINGERS):
            if not flag[t, fi]:
                continue
            obj = obj_names[which[t, fi]]
            best = (0.03, None, None)
            for g in cik.dp_geoms[f]:
                for g2 in cik.obj_geoms[obj]:
                    dd = mujoco.mj_geomDistance(m, cik.d, g, g2, 0.03, ft)
                    if dd < best[0]:
                        best = (dd, g, ft.copy())
            if best[1] is None:
                continue
            dd, g, ft_ = best
            n = ft_[3:] - ft_[:3]
            if dd < 0:
                n = -n
            if np.linalg.norm(n) < 1e-6:
                continue
            n /= np.linalg.norm(n)
            if rest[obj][t]:
                n[2] = 0.0
                if np.linalg.norm(n) < 0.3:
                    continue
                n /= np.linalg.norm(n)
            b = m.geom_bodyid[g]
            pt_local = cik.d.xmat[b].reshape(3, 3).T @ (ft_[:3] - cik.d.xpos[b])
            def point(q):
                hm.set(P[t], Q[t], q)
                return cik.d.xpos[b] + cik.d.xmat[b].reshape(3, 3) @ pt_local
            p0 = point(F[t])
            Jc = np.zeros((3, len(fj[f])))
            for k, j in enumerate(fj[f]):
                q = F[t].copy(); h = 1e-4
                q[j] += h
                Jc[:, k] = (point(q) - p0) / h
            hm.set(P[t], Q[t], F[t])
            step = Jc.T @ np.linalg.solve(Jc @ Jc.T + damp * np.eye(3), n)
            s = np.abs(step).max() * 0.01
            if s > max_rad:
                step *= max_rad / s
            D[t, fj[f]] = step
    return D
