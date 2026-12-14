"""Offline retargeting: build the joint-space plan that main.py replays.

The plan maps the human MANO reference of one task onto the Sharpa Wave hands:

* the wrist pose joint target comes from the bench hand correspondence
  (`conf/evaluation/hands/sharpa_wave/correspondence.yaml`, axes transposed, no position offset);
* the 22 finger joints are solved per reference frame by damped Gauss-Newton on the task MJCF,
  matching the bench's 21 hand keypoints (wrist frame + four body origins per finger), with
  multi-start initialisation, a continuity preference and a temporal smoothing pass.

The result is a (T, ...) joint-space trajectory stored in plan.npz next to this file.

    python retarget.py --task /path/to/task --output plan.npz
"""
import argparse
import numpy as np
import h2r_io
import mujoco

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
KEYPOINT_BODIES = {
    "thumb": ["{s}_thumb_MC", "{s}_thumb_PP", "{s}_thumb_DP", "{s}_thumb_fingertip"],
    "index": ["{s}_index_PP", "{s}_index_MP", "{s}_index_DP", "{s}_index_fingertip"],
    "middle": ["{s}_middle_PP", "{s}_middle_MP", "{s}_middle_DP", "{s}_middle_fingertip"],
    "ring": ["{s}_ring_PP", "{s}_ring_MP", "{s}_ring_DP", "{s}_ring_fingertip"],
    "pinky": ["{s}_pinky_PP", "{s}_pinky_MP", "{s}_pinky_DP", "{s}_pinky_fingertip"],
}
# MANO 16 joints + five tips, reordered to wrist, then thumb..pinky, four keypoints each
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
MANO_AXES_IN_WRIST = {
    "right": [[0, -1, 0], [0, 0, 1], [-1, 0, 0]],
    "left": [[0, -1, 0], [0, 0, -1], [1, 0, 0]],
}
TIP_IDX = np.array([4, 8, 12, 16, 20])
RESTARTS = 7
WRIST_JITTER = 0.012
ROT_JITTER = 0.6
TIE_M = 0.003


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def exp_so3(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3) + skew(w)
    K = skew(w / th)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = np.zeros(4)
    q[0] = (R[k, j] - R[j, k]) / s
    q[1 + i] = 0.25 * s
    q[1 + j] = (R[j, i] + R[i, j]) / s
    q[1 + k] = (R[k, i] + R[i, k]) / s
    return q / np.linalg.norm(q)


class HandIK:
    """Damped Gauss-Newton IK of one Sharpa hand onto 21 world keypoints."""

    def __init__(self, model, data, side, semantics):
        self.model, self.data, self.side = model, data, side
        self.bodies = [semantics["hands"][side]["wrist_body"]] + [
            b.format(s=side) for f in FINGERS for b in KEYPOINT_BODIES[f]]
        self.kid = np.array([model.body(b).id for b in self.bodies])
        js = semantics["hands"][side]["fingers"]["joints"]
        self.fdof = np.array([model.jnt_dofadr[model.joint(j).id] for j in js])
        self.fqadr = np.array([model.jnt_qposadr[model.joint(j).id] for j in js])
        self.flim = np.array([model.jnt_range[model.joint(j).id] for j in js])
        self.wqadr = model.jnt_qposadr[model.joint(semantics["hands"][side]["arm"]["joints"][0]).id]

    def keypoints(self, pos, rot, qf):
        d = self.data
        d.qpos[self.wqadr:self.wqadr + 3] = pos
        d.qpos[self.wqadr + 3:self.wqadr + 7] = mat_to_quat(rot)
        d.qpos[self.fqadr] = qf
        mujoco.mj_kinematics(self.model, d)
        return d.xpos[self.kid].copy()

    def solve(self, target, pos0, rot0, qf0, weights, pen=(0.0, 0.0, 0.0), iters=60, tol=1e-5):
        p, R, qf = np.array(pos0, float), np.array(rot0, float), np.array(qf0, float)
        nf = len(self.fdof)
        J = np.zeros((21 * 3, 6 + nf))
        W = np.repeat(np.asarray(weights, float), 3)
        wp, wr, wj = pen
        for _ in range(iters):
            cur = self.keypoints(p, R, qf)
            err = (target - cur).reshape(-1)
            J[:, 0:3] = np.tile(np.eye(3), (21, 1))
            for k in range(21):
                J[3 * k:3 * k + 3, 3:6] = -skew(cur[k] - p)
            for k, bid in enumerate(self.kid):
                jp = np.zeros((3, self.model.nv))
                jr = np.zeros((3, self.model.nv))
                mujoco.mj_jacBody(self.model, self.data, jp, jr, int(bid))
                J[3 * k:3 * k + 3, 6:] = jp[:, self.fdof]
            A = J * W[:, None]
            H = A.T @ A
            g = A.T @ (err * W)
            H[6:, 6:] += wj * np.eye(nf)
            H[0:3, 0:3] += wp * np.eye(3)
            H[3:6, 3:6] += wr * np.eye(3)
            H += 1e-4 * np.eye(H.shape[0])
            dq = np.linalg.solve(H, g)
            dq[:6] = np.clip(dq[:6], -0.05, 0.05)
            dq[6:] = np.clip(dq[6:], -0.4, 0.4)
            p = p + dq[0:3]
            R = exp_so3(dq[3:6]) @ R
            qf = np.clip(qf + dq[6:], self.flim[:, 0], self.flim[:, 1])
            if np.abs(dq).max() < tol:
                break
        cur = self.keypoints(p, R, qf)
        return p, R, qf, np.linalg.norm(cur - target, axis=-1)


def reference(task):
    demo = task.demo
    kp, wp, wR = {}, {}, {}
    for s in task.hand_sides:
        kp[s] = demo.arrays[f"{s}_joints_m"][:, list(MANO_KEYPOINT_INDICES)]
        mq = demo.arrays[f"{s}_mano_quat"]
        axes = np.array(MANO_AXES_IN_WRIST[s], float)
        wR[s] = np.stack([quat_to_mat(q) for q in mq[:, 0]]) @ axes.T
        wp[s] = kp[s][:, 0].copy()
    return kp, wp, wR


def gauss_time(x, sigma):
    x = np.asarray(x, float)
    n = int(np.ceil(4 * sigma))
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(x, ((n, n),) + ((0, 0),) * (x.ndim - 1), mode="edge")
    flat = pad.reshape(pad.shape[0], -1)
    out = np.stack([np.convolve(flat[:, j], k, mode="valid") for j in range(flat.shape[1])], axis=-1)
    return out.reshape(x.shape)


def solve_frame(ik, target, prev, w, rng):
    p0, R0, q0 = prev
    best = None
    cands = [(p0, R0, q0)]
    for _ in range(RESTARTS):
        cands.append((p0 + rng.normal(0, WRIST_JITTER, 3), exp_so3(rng.normal(0, ROT_JITTER, 3)) @ R0,
                      rng.uniform(ik.flim[:, 0], ik.flim[:, 1])))
    for i, (p, R, q) in enumerate(cands):
        pp, pR, pf, e = ik.solve(target, p, R, q, w, pen=(0, 0, 1e-4), iters=90)
        m = e.mean()
        if best is None or m < best[0] - (TIE_M if i == 0 else 0.0):
            best = (m, pp, pR, pf, e)
    return best


def build(task, tip_weight=2.0, seed=12345, verbose=True):
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    data = mujoco.MjData(model)
    kp, wp, wR = reference(task)
    sem = task.robot.semantics
    T = len(task.demo.time_s)
    rng = np.random.default_rng(seed)
    out = {"time_s": task.demo.time_s.copy()}
    for s in task.hand_sides:
        ik = HandIK(model, data, s, sem)
        w = np.ones(21)
        w[TIP_IDX] = tip_weight
        prev = (wp[s][0].copy(), wR[s][0].copy(), np.clip(0.0, ik.flim[:, 0], ik.flim[:, 1]))
        P = np.zeros((T, 3)); Rm = np.zeros((T, 3, 3)); Q = np.zeros((T, len(ik.fdof))); E = np.zeros((T, 21))
        for i in range(T):
            m, pp, pR, pf, e = solve_frame(ik, kp[s][i], prev, w, rng)
            P[i], Rm[i], Q[i], E[i] = pp, pR, pf, e
            prev = (pp, pR, pf)
        if verbose:
            print(f"[raw] {s} mean {E.mean()*100:.2f} cm tip {E[:, TIP_IDX].mean()*100:.2f} "
                  f"worst-frame mean {E.mean(1).max()*100:.2f} tip {E[:, TIP_IDX].mean(1).max()*100:.2f}")
        Ps, Qs = gauss_time(P, 2.0), gauss_time(Q, 2.0)
        quats = np.stack([mat_to_quat(r) for r in Rm])
        quats *= np.sign(quats[:, :1])
        qs = gauss_time(quats, 2.0)
        qs /= np.linalg.norm(qs, axis=-1, keepdims=True)
        Rs = np.stack([quat_to_mat(q) for q in qs])
        P2 = np.zeros((T, 3)); R2 = np.zeros((T, 3, 3)); Q2 = np.zeros((T, len(ik.fdof))); E2 = np.zeros((T, 21))
        for i in range(T):
            pp, pR, pf, e = ik.solve(kp[s][i], Ps[i], Rs[i], Qs[i], w, pen=(0.5, 0.5, 0.05), iters=60)
            P2[i], R2[i], Q2[i], E2[i] = pp, pR, pf, e
        if verbose:
            print(f"[smoothed] {s} mean {E2.mean()*100:.2f} cm tip {E2[:, TIP_IDX].mean()*100:.2f} "
                  f"worst-frame mean {E2.mean(1).max()*100:.2f} tip {E2[:, TIP_IDX].mean(1).max()*100:.2f}")
        useS = E2.mean(1).max() < E.mean(1).max()
        out[f"wrist_pos_{s}"] = P2 if useS else P
        out[f"wrist_quat_{s}"] = qs if useS else np.stack([mat_to_quat(r) for r in Rm])
        out[f"finger_q_{s}"] = Q2 if useS else Q
        out[f"ik_err_{s}"] = E2 if useS else E
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, help="task package directory")
    ap.add_argument("--output", default=None, help="plan file (default: plan.npz next to this file)")
    ap.add_argument("--tip-weight", type=float, default=2.0)
    args = ap.parse_args()
    task = h2r_io.load_task(args.task)
    out = build(task, tip_weight=args.tip_weight)
    path = args.output or str(__file__.rsplit("/", 1)[0] + "/plan.npz")
    np.savez(path, **out)
    print("wrote", path)


if __name__ == "__main__":
    main()
