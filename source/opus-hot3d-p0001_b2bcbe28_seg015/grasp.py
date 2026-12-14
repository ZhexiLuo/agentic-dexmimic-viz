"""Grasp shaping: extra flexion on the pinching fingers during contact phases so the position servos squeeze."""

import numpy as np
from retarget import FINGER_NAMES

IDX = {n: i for i, n in enumerate(FINGER_NAMES)}

# Joint -> relative weight of the closing offset (flexion joints of pinching fingers).
DEFAULT_SQUEEZE = {
    "thumb_CMC_FE": 0.5, "thumb_MCP_FE": 1.0, "thumb_IP": 1.0,
    "index_MCP_FE": 1.0, "index_PIP": 1.0, "index_DIP": 0.6,
    "middle_MCP_FE": 1.0, "middle_PIP": 1.0, "middle_DIP": 0.6,
}


def contact_window(time_s, start_s, end_s, ramp_s=0.3):
    t = np.asarray(time_s)
    up = np.clip((t - start_s) / ramp_s, 0, 1)
    down = np.clip((end_s - t) / ramp_s, 0, 1)
    w = np.minimum(up, down)
    return w * w * (3 - 2 * w)  # smoothstep


def squeeze(fingers, window, amount, weights=DEFAULT_SQUEEZE, lo=None, hi=None):
    out = np.array(fingers, float).copy()
    for n, wgt in weights.items():
        out[:, IDX[n]] += amount * wgt * window
    if lo is not None:
        out = np.clip(out, lo, hi)
    return out


# Pad points (body, offset in body frame) from the bench correspondence: middle of each fingertip pad.
PADS = {"thumb": ("thumb_fingertip", np.array([0.001396, 0.0, 0.000319])),
        "index": ("index_fingertip", np.array([0.003567, 0.0, -0.001245])),
        "middle": ("middle_fingertip", np.array([0.003567, 0.0, -0.001245]))}


def pad_points(kin):
    import mujoco  # noqa: F401
    pts = []
    for f, (b, off) in PADS.items():
        bid = kin.m.body(f"{kin.side}_{b}").id
        pts.append(kin.d.xpos[bid] + kin.d.xmat[bid].reshape(3, 3) @ off)
    return np.array(pts)


def _solve_fingers(kin, P, Q, f, ref_kp, pad_bodies, pad_offs, tgt_w, w_pad, iters, w_kp=None, wrist=False,
                   P0=None, Q0=None, w_wrist=(30.0, 1.0)):
    """IK on finger joints (and optionally wrist pose) -> (P, Q, f). Wrist is regularized toward (P0, Q0)."""
    import mujoco
    from scipy.spatial.transform import Rotation
    jac = np.zeros((3, kin.m.nv))
    w_kp = np.ones(len(kin.bodies)) if w_kp is None else w_kp
    cols = kin.dofs if wrist else kin.fv
    P, Q = np.array(P, float), np.array(Q, float)
    for _ in range(iters):
        kin.set(P, Q, f)
        rows, res = [], []
        pts = kin.points()
        for k, b in enumerate(kin.bodies):
            mujoco.mj_jacBody(kin.m, kin.d, jac, None, b)
            rows.append(np.sqrt(w_kp[k]) * jac[:, cols])
            res.append(np.sqrt(w_kp[k]) * (ref_kp[k] - pts[k]))
        for k, (b, off) in enumerate(zip(pad_bodies, pad_offs)):
            if tgt_w[k] is None:
                continue
            p = kin.d.xpos[b] + kin.d.xmat[b].reshape(3, 3) @ off
            mujoco.mj_jac(kin.m, kin.d, jac, None, p, b)
            rows.append(np.sqrt(w_pad[k]) * jac[:, cols])
            res.append(np.sqrt(w_pad[k]) * (tgt_w[k] - p))
        if wrist:
            Jw = np.zeros((6, len(cols)))
            Jw[:3, :3] = np.eye(3) * np.sqrt(w_wrist[0])
            cur = Rotation.from_quat(Q, scalar_first=True)
            Jw[3:, 3:6] = cur.as_matrix() * np.sqrt(w_wrist[1])
            rows.append(Jw)
            res.append(np.r_[np.sqrt(w_wrist[0]) * (P0 - P),
                             np.sqrt(w_wrist[1]) * (Rotation.from_quat(Q0, scalar_first=True) * cur.inv()).as_rotvec()])
        J, r = np.vstack(rows), np.concatenate(res)
        dq = np.linalg.solve(J.T @ J + 1e-4 * np.eye(J.shape[1]), J.T @ r)
        if wrist:
            P = P + dq[:3]
            Q = (Rotation.from_quat(Q, scalar_first=True) * Rotation.from_rotvec(dq[3:6])).as_quat(scalar_first=True)
            dq = dq[6:]
        f = np.clip(f + dq, kin.lo, kin.hi)
        if np.linalg.norm(dq) < 1e-5:
            break
    return P, Q, f


def pinch_ik(kin, P, Q, F, obj_pos, obj_quat, phase, depth, faces, x_limit, side_sign, edge=0.073,
             below=-0.014, out_margin=0.02, w_pad=10.0, iters=25, w_wrist=(1.0, 0.02), w_kp=1.0):
    """Finger joints for an edge pinch: thumb pad under the plate (pressing +y on face faces[0]),
    index/middle pads on top (pressing -y on face faces[1]), object frame, at x within x_limit of the edge.

    phase[t] in [0, 3]: 0 = free (kinematic retarget), 0..1 = thumb moves out beyond the edge and below the
    plate, 1..2 = thumb slides in under the plate, 2..3 = squeeze depth ramps in. Frames are solved in order
    with warm start, so the thumb follows a collision-free path around the edge.
    """
    from scipy.spatial.transform import Rotation
    T = len(P)
    out = np.array(F, float).copy()
    outP, outQ = np.array(P, float).copy(), np.array(Q, float).copy()
    pad_bodies = [kin.m.body(f"{kin.side}_{b}").id for b, _ in PADS.values()]
    pad_offs = [o for _, o in PADS.values()]
    prev = None
    x_out = side_sign * (edge + out_margin)
    x_in = side_sign * x_limit
    for t in range(T):
        u = phase[t]
        if u <= 0:
            prev = None
            continue
        f0 = out[t] if prev is None else np.clip(prev + (F[t] - F[t - 1]), kin.lo, kin.hi)
        kin.set(P[t], Q[t], F[t])
        ref_kp = kin.points()
        Ro = Rotation.from_quat(obj_quat[t], scalar_first=True)
        stages = [u] if prev is not None else list(np.linspace(min(0.05, u), u, 15))
        f = f0
        if prev is None:
            pw, qw = P[t].copy(), Q[t].copy()
        else:
            pw = prevP + (P[t] - P[t - 1])
            qw = (Rotation.from_quat(Q[t], scalar_first=True) * Rotation.from_quat(Q[t - 1], scalar_first=True).inv()
                  * Rotation.from_quat(prevQ, scalar_first=True)).as_quat(scalar_first=True)
        for us in stages:
            kin.set(pw, qw, f)
            loc = Ro.inv().apply(pad_points(kin) - obj_pos[t])
            tgt = target_pads(loc, us, depth, faces, x_out, x_in, below, side_sign)
            tgt_w = [Ro.apply(p) + obj_pos[t] for p in tgt]
            pw, qw, f = _solve_fingers(kin, pw, qw, f, ref_kp, pad_bodies, pad_offs, tgt_w,
                                       [w_pad, w_pad, w_pad], iters, wrist=True, P0=P[t], Q0=Q[t], w_wrist=w_wrist, w_kp=np.full(21, w_kp))
        out[t] = f
        outP[t], outQ[t] = pw, qw
        prev, prevP, prevQ = f, pw, qw
    return outP, outQ, out


def target_pads(loc, u, depth, faces, x_out, x_in, below, side_sign):
    d = depth * np.clip(u - 2, 0, 1)
    tgt = loc.copy()
    tgt[1:, 1] = faces[1] - d
    tgt[1:, 0] = np.minimum(tgt[1:, 0], x_in) if side_sign > 0 else np.maximum(tgt[1:, 0], x_in)
    a, b = np.clip(u, 0, 1), np.clip(u - 1, 0, 1)
    above = faces[1] + 0.015
    if u <= 1:
        y = above if a < 0.5 else above + (2 * a - 1) * (below - above)
        tgt[0] = [x_out, y, loc[0, 2]]
    elif u <= 2:
        tgt[0] = [(1 - b) * x_out + b * x_in, below, loc[0, 2]]
    else:
        c = np.clip(u - 2, 0, 1)
        tgt[0] = [x_in, (1 - c) * below + c * (faces[0] + depth), loc[0, 2]]
    return tgt
