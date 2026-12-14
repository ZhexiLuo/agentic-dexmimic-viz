"""Kinematic retargeting of the MANO reference hand to the Sharpa Wave hand (left, free wrist).

The targets follow the benchmark correspondence: the wrist measurement frame (MANO wrist position and
rotation times the fixed axis permutation), 16 MANO joint keypoints mapped onto finger body origins,
the 5 MANO joint tips onto fingertip-body origins and the 5 MANO fingertip vertices onto the pad points.
Solved per frame with damped least squares on MuJoCo Jacobians (wrist 6-DoF with a prior towards the
human wrist frame, 22 finger joints within limits), warm started from the previous frame.
"""

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

MANO_IDX = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
TIP_VERTS = [766, 327, 442, 578, 694]
MANO_AXES_LEFT = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
KP_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
PAD = {"thumb": [0.001396, 0.0, 0.000319]}
PAD_DEFAULT = [0.003567, 0.0, -0.001245]


def human_targets(task, side="left"):
    """Wrist position (T,3), wrist-frame rotation (T,3,3), 21 keypoints (T,21,3), 5 pad tips (T,5,3)."""
    h = task.demo.hands[side]
    kp = np.asarray(h.joints_m)[:, MANO_IDX]
    tips = np.asarray(h.vertices_m)[:, TIP_VERTS]
    rm = R.from_quat(np.asarray(h.mano_quat)[:, 0][:, [1, 2, 3, 0]]).as_matrix()
    rw = rm @ MANO_AXES_LEFT.T
    return np.asarray(h.mano_trans, float), rw, kp, tips


class HandModel:
    def __init__(self, scene_xml, side="left"):
        self.m = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.side = side
        wj = m.joint(f"{side}_wrist_joint")
        self.wq, self.wv = int(wj.qposadr[0]), int(wj.dofadr[0])
        self.finger_names = [m.joint(i).name for i in range(m.njnt)
                             if m.joint(i).name.startswith(side + "_") and m.jnt_type[i] == 3]
        self.fq = np.array([m.joint(n).qposadr[0] for n in self.finger_names])
        self.fv = np.array([m.joint(n).dofadr[0] for n in self.finger_names])
        self.lo = np.array([m.joint(n).range[0] for n in self.finger_names])
        self.hi = np.array([m.joint(n).range[1] for n in self.finger_names])
        self.wrist_body = m.body(f"{side}_hand_C_MC").id
        # point list: (body id, local offset)
        pts = [(self.wrist_body, np.zeros(3))]
        for f in FINGERS:
            for b in KP_BODIES[f]:
                pts.append((m.body(f"{side}_{b}").id, np.zeros(3)))
        for f in FINGERS:
            pts.append((m.body(f"{side}_{f}_fingertip").id, np.array(PAD.get(f, PAD_DEFAULT))))
        self.pts = pts

    def set(self, wpos, wquat, fq):
        d = self.d
        d.qpos[self.wq:self.wq + 3] = wpos
        d.qpos[self.wq + 3:self.wq + 7] = wquat
        d.qpos[self.fq] = fq
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)

    def points(self):
        d = self.d
        return np.array([d.xpos[b] + d.xmat[b].reshape(3, 3) @ o for b, o in self.pts])

    def jacobians(self):
        m, d = self.m, self.d
        cols = np.concatenate([np.arange(self.wv, self.wv + 6), self.fv])
        J = np.zeros((len(self.pts), 3, len(cols)))
        jp = np.zeros((3, m.nv))
        for i, (b, o) in enumerate(self.pts):
            p = d.xpos[b] + d.xmat[b].reshape(3, 3) @ o
            mujoco.mj_jac(m, d, jp, None, p, b)
            J[i] = jp[:, cols]
        return J


def solve_sequence(hm, wpos, wrot, kp, tips, iters=60, w_prior_pos=3.0, w_prior_rot=0.3, damping=1e-3,
                   verbose=False):
    """Per-frame IK. Returns wrist positions (T,3), wrist quats wxyz (T,4), finger q (T,22), errors."""
    T = len(wpos)
    targets = np.concatenate([kp, tips], axis=1)  # (T,26,3)
    # weights: wrist 1, keypoints 1, pads 1.5
    wts = np.ones(26); wts[21:] = 1.5
    q = np.clip(np.zeros(len(hm.fq)), hm.lo, hm.hi)
    out_p, out_q, out_f, errs = [], [], [], []
    p_cur, r_cur = wpos[0].copy(), R.from_matrix(wrot[0])
    for t in range(T):
        if t == 0:
            p_cur, r_cur = wpos[0].copy(), R.from_matrix(wrot[0])
        else:  # carry over the previous offset from the human wrist
            p_cur = wpos[t] + (out_p[-1] - wpos[t - 1])
            r_cur = R.from_matrix(wrot[t]) * (R.from_matrix(wrot[t - 1]).inv() * R.from_quat(out_q[-1][[1, 2, 3, 0]]))
        n_it = iters * 3 if t == 0 else iters
        for it in range(n_it):
            qw = r_cur.as_quat()[[3, 0, 1, 2]]
            hm.set(p_cur, qw, q)
            P = hm.points()
            e = (targets[t] - P) * wts[:, None]
            J = hm.jacobians() * wts[:, None, None]
            Jf = J.reshape(-1, J.shape[-1]); ef = e.reshape(-1)
            # priors on wrist deviation from human
            dp = wpos[t] - p_cur
            dr = (r_cur.inv() * R.from_matrix(wrot[t])).as_rotvec()  # local frame, matches free-joint dofs
            Jp = np.zeros((6, Jf.shape[1])); Jp[0:3, 0:3] = np.eye(3) * w_prior_pos; Jp[3:6, 3:6] = np.eye(3) * w_prior_rot
            ep = np.concatenate([dp * w_prior_pos, dr * w_prior_rot])
            A = np.vstack([Jf, Jp]); b = np.concatenate([ef, ep])
            dx = np.linalg.solve(A.T @ A + damping * np.eye(A.shape[1]), A.T @ b)
            dx = np.clip(dx, -0.2, 0.2)
            p_cur = p_cur + dx[0:3]
            # mujoco free joint angular velocity is in the body (local) frame
            r_cur = r_cur * R.from_rotvec(dx[3:6])
            q = np.clip(q + dx[6:], hm.lo, hm.hi)
        qw = r_cur.as_quat()[[3, 0, 1, 2]]
        hm.set(p_cur, qw, q)
        P = hm.points()
        err_kp = np.linalg.norm(P[:21] - kp[t], axis=1).mean()
        err_tip = np.linalg.norm(P[21:] - tips[t], axis=1).mean()
        out_p.append(p_cur.copy()); out_q.append(qw.copy()); out_f.append(q.copy()); errs.append((err_kp, err_tip))
        if verbose and t % 60 == 0:
            print(t, err_kp, err_tip, flush=True)
    return np.array(out_p), np.array(out_q), np.array(out_f), np.array(errs)
