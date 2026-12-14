"""Offline planner: fixed face-pinch grasp + per-frame wrist pose optimisation trading hand-keypoint fidelity
against plate pose tracking (plate assumed rigidly held). Writes plan.npz used by the controller."""
import argparse
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

from kin import Hand, human_wrist, rot_to_wxyz, wxyz_to_rot

PLATE_R, PLATE_H = 0.05, 0.005


def face_residuals(pads, pad_n, plate_rot_in_w, plate_pos_in_w, assign, pen):
    """Pads (in wrist frame) onto plate faces: assign maps finger index -> +1/-1 face."""
    res = []
    for i, s in assign.items():
        loc = plate_rot_in_w.inv().apply(pads[i] - plate_pos_in_w)
        res.append((loc[1] * s - (PLATE_H - pen)) * 3.0)                  # on the face, slightly inside
        r = np.hypot(loc[0], loc[2])
        res.append(max(r - 0.038, 0.0) * 3.0)                              # within the face
        n = plate_rot_in_w.inv().apply(pad_n[i])
        res.append((n[1] * s + 1.0) * 0.02)                                # pad faces the plate
    return np.array(res)


def grasp_ik(H, hk_loc, plate_rot, plate_pos, assign, pen, q0):
    """Finger joints and a small wrist correction so the pads pinch the plate near the human hand pose."""
    lo = np.concatenate([H.fj_range[:, 0], -0.05 * np.ones(3), -0.4 * np.ones(3)])
    hi = np.concatenate([H.fj_range[:, 1], 0.05 * np.ones(3), 0.4 * np.ones(3)])

    def res(x):
        q, dp, dr = x[:22], x[22:25], R.from_rotvec(x[25:28])
        kp, pads, pn = H.local_points(q)
        kp = dr.apply(kp) + dp
        pads = dr.apply(pads) + dp
        pn = dr.apply(pn)
        return np.concatenate([(kp - hk_loc).ravel(), face_residuals(pads, pn, plate_rot, plate_pos, assign, pen)])

    x0 = np.concatenate([q0, np.zeros(6)])
    s = least_squares(res, x0, bounds=(lo, hi), max_nfev=60)
    return s.x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--spec-ref", required=True, help="grid_reference.npz of the metric spec (human keypoints)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--w-obj", type=float, default=1.0)
    ap.add_argument("--grasp-frame", type=int, default=0)
    args = ap.parse_args()
    H = Hand(args.task)
    task = H.task
    z = np.load(args.spec_ref)
    hk = z["hand_left_keypoints_m"]
    wp, wr = human_wrist(task)
    pp, pq = task.demo.part_pose("plate")
    prot = wxyz_to_rot(pq)
    T = len(pp)
    g = args.grasp_frame
    # plate pose in human wrist frame at the grasp frame
    G_rot = wr[g].inv() * prot[g]
    G_pos = wr[g].inv().apply(pp[g] - wp[g])
    hk_loc = wr[g].inv().apply(hk[g] - wp[g])
    assign = {0: -1, 1: +1, 2: +1}   # thumb on -y face, index+middle on +y face (opposition pinch)
    best = None
    for a in [{0: -1, 1: +1, 2: +1}, {0: +1, 1: -1, 2: -1}]:
        x = grasp_ik(H, hk_loc, G_rot, G_pos, a, 0.004, H.fj_range.mean(1) * 0.4)
        kp, pads, pn = H.local_points(x[:22])
        dr = R.from_rotvec(x[25:28])
        kp = dr.apply(kp) + x[22:25]
        pads = dr.apply(pads) + x[22:25]
        e = np.linalg.norm(kp - hk_loc, axis=1)
        fr = face_residuals(pads, dr.apply(pn), G_rot, G_pos, a, 0.004)
        print("assign", a, "kp", e.mean() * 100, "tips", e[[4, 8, 12, 16, 20]].mean() * 100, "face", np.round(fr, 3))
        score = e.mean() + np.abs(fr).sum()
        if best is None or score < best[0]:
            best = (score, x, a)
    _, x, assign = best
    qg = x[:22]
    # Robot wrist frame -> plate:  wrist_robot = wrist_human(g) * D, so plate in robot wrist = D^-1 * G
    D_rot, D_pos = R.from_rotvec(x[25:28]), x[22:25]
    # kp_robot_world = W * (D * kp_local) ; define K = D * kp_local in "virtual" frame W = human-like wrist frame
    kp_loc, _, _ = H.local_points(qg)
    K = D_rot.apply(kp_loc) + D_pos                     # keypoints in virtual frame
    # plate in virtual frame stays G (grasp made at frame g)
    # Per-frame virtual wrist pose V(t): keypoints V*K vs hk(t); plate V*G vs ref(t)
    thr_k, thr_t, thr_o, thr_p = 0.04, 0.03, np.deg2rad(30), 0.05
    tips = [4, 8, 12, 16, 20]
    Vp = np.zeros((T, 3))
    Vr = []
    x0 = np.concatenate([wp[0], wr[0].as_rotvec()])
    stats = []
    for t in range(T):
        def res(v):
            Rv = R.from_rotvec(v[3:])
            kw = Rv.apply(K) + v[:3]
            ek = np.linalg.norm(kw - hk[t], axis=1)
            ro = Rv * G_rot
            eo = (ro * prot[t].inv()).magnitude()
            po = Rv.apply(G_pos) + v[:3]
            ep = np.linalg.norm(po - pp[t])
            r = [ek / thr_k / np.sqrt(21), ek[tips] / thr_t / np.sqrt(5) * 0.7,
                 [args.w_obj * eo / thr_o, args.w_obj * ep / thr_p]]
            return np.concatenate(r)
        if t == 0:
            x0 = np.concatenate([wp[0] + wr[0].apply(D_pos) * 0, (wr[0]).as_rotvec()])
        s = least_squares(res, x0, max_nfev=30)
        if t % 100 == 0: print("frame", t, flush=True)
        x0 = s.x
        Rv = R.from_rotvec(s.x[3:])
        ek = np.linalg.norm(Rv.apply(K) + s.x[:3] - hk[t], axis=1)
        eo = np.degrees(((Rv * G_rot) * prot[t].inv()).magnitude())
        ep = np.linalg.norm(Rv.apply(G_pos) + s.x[:3] - pp[t])
        stats.append([ek.mean(), ek[tips].mean(), eo, ep])
        Vp[t] = s.x[:3]
        Vr.append(Rv)
    stats = np.array(stats)
    print("max kp %.3f tip %.3f ori %.1f pos %.3f" % tuple(stats.max(0)))
    bad = (stats[:, 0] > thr_k) | (stats[:, 1] > thr_t) | (stats[:, 2] > 30) | (stats[:, 3] > thr_p)
    print("frames violating (kinematic):", bad.sum())
    Vr = R.concatenate(Vr)
    # robot wrist = V * D
    Wr = Vr * D_rot
    Wp = Vp + Vr.apply(D_pos)
    np.savez(args.out, wrist_pos=Wp, wrist_wxyz=rot_to_wxyz(Wr), q_grasp=qg, stats=stats,
             assign=np.array([[k, v] for k, v in assign.items()]), finger_joints=np.array(H.finger_joints))


if __name__ == "__main__":
    main()
