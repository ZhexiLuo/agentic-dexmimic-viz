"""Keypoint IK retargeting: MANO-21 human keypoints -> Sharpa Wave wrist pose + 22 finger joints per hand.

The cost matches the benchmark's hand correspondence: the wrist measurement frame (origin of `<side>_hand_C_MC`)
and the 20 body origins of keypoints.yaml must coincide with the MANO-21 joints reordered
wrist, thumb, index, middle, ring, pinky.
"""
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

# MANO stores wrist, index, middle, pinky, ring, thumb joints, then five tips (benchmark order mapping).
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
KEYPOINT_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
# MANO wrist axes expressed in the robot wrist frame (benchmark correspondence).
MANO_AXES = {"right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
             "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)}
TIP_IDX = [4, 8, 12, 16, 20]


class HandKinematics:
    def __init__(self, model, side, finger_joints):
        self.m, self.side = model, side
        self.d = mujoco.MjData(model)
        self.free_q = model.jnt_qposadr[model.joint(f"{side}_wrist_joint").id]
        self.fq = np.array([model.jnt_qposadr[model.joint(j).id] for j in finger_joints])
        self.lo = np.array([model.jnt_range[model.joint(j).id][0] for j in finger_joints])
        self.hi = np.array([model.jnt_range[model.joint(j).id][1] for j in finger_joints])
        self.wrist_body = model.body(f"{side}_hand_C_MC").id
        self.bodies = [self.wrist_body] + [model.body(f"{side}_{b}").id for f in KEYPOINT_BODIES.values() for b in f]

    def keypoints(self, pos, quat_wxyz, fingers):
        d = self.d
        d.qpos[self.free_q:self.free_q + 3] = pos
        d.qpos[self.free_q + 3:self.free_q + 7] = quat_wxyz
        d.qpos[self.fq] = fingers
        mujoco.mj_kinematics(self.m, d)
        return d.xpos[self.bodies].copy()


def wxyz(rot):
    x, y, z, w = rot.as_quat()
    return np.array([w, x, y, z])


def solve_hand(kin, target_seq, weights=None, smooth=0.3, finger_reg=0.02):
    """Sequential IK over frames. target_seq: (T, 21, 3). Returns pos (T,3), quat wxyz (T,4), fingers (T,22)."""
    T = len(target_seq)
    w = np.ones(21) if weights is None else weights
    nf = len(kin.fq)
    q0 = np.clip(np.zeros(nf), kin.lo, kin.hi)
    poses, quats, fingers = [], [], []
    # Initial wrist rotation from the MANO-like frame implied by keypoints: use a fit on frame 0 via several starts.
    prev = None
    for t in range(T):
        tgt = target_seq[t]
        if prev is None:
            best = None
            for rv0 in R.random(24, random_state=0):
                x0 = np.r_[tgt[0], rv0.as_rotvec(), q0]
                r = _solve(kin, tgt, x0, w, None, 0.0, finger_reg)
                if best is None or r.cost < best.cost:
                    best = r
            x = best.x
        else:
            x = _solve(kin, tgt, prev, w, prev, smooth, finger_reg).x
        prev = x
        poses.append(x[:3].copy())
        quats.append(wxyz(R.from_rotvec(x[3:6])))
        fingers.append(x[6:].copy())
    return np.array(poses), np.array(quats), np.array(fingers)


def _solve(kin, tgt, x0, w, prev, smooth, finger_reg):
    nf = len(kin.fq)
    lo = np.r_[[-np.inf] * 6, kin.lo]
    hi = np.r_[[np.inf] * 6, kin.hi]
    x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)

    def res(x):
        kp = kin.keypoints(x[:3], wxyz(R.from_rotvec(x[3:6])), x[6:])
        r = ((kp - tgt) * w[:, None]).ravel()
        extra = [finger_reg * x[6:]]
        if prev is not None:
            extra.append(smooth * (x - prev) * np.r_[np.ones(3) * 3, np.ones(3) * 0.1, np.ones(nf) * 0.05])
        return np.concatenate([r] + extra)

    return least_squares(res, x0, bounds=(lo, hi), method="trf", x_scale="jac", max_nfev=200)


def human_keypoints(demo, side):
    return np.asarray(demo.hands[side].joints_m)[:, MANO_KEYPOINT_INDICES]


# Keypoint indices (benchmark order): 0 wrist; thumb 1-4; index 5-8; middle 9-12; ring 13-16; pinky 17-20.
FINGER_KP = {"thumb": [1, 2, 3, 4], "index": [5, 6, 7, 8], "middle": [9, 10, 11, 12],
             "ring": [13, 14, 15, 16], "pinky": [17, 18, 19, 20]}


def closure_targets(kp, amount, fingers=("index", "middle", "ring", "pinky"), thumb_share=0.5):
    """Pinch-closure: move distal keypoints of the thumb toward the opposing fingertips and vice versa.

    kp: (21,3) human keypoints of one frame; amount: total closing distance (m). Returns modified copy.
    The first (base) keypoint of each finger is kept; the 2nd/3rd/4th move by 1/3, 2/3, 1 of the share.
    """
    out = kp.copy()
    if amount <= 0:
        return out
    thumb_tip = kp[4]
    finger_tips = np.mean([kp[FINGER_KP[f][3]] for f in fingers], axis=0)
    for f in ("thumb",) + tuple(fingers):
        idx = FINGER_KP[f]
        goal = finger_tips if f == "thumb" else thumb_tip
        share = thumb_share if f == "thumb" else 1 - thumb_share
        direction = goal - kp[idx[3]]
        n = np.linalg.norm(direction)
        if n < 1e-6:
            continue
        step = direction / n * min(amount * share, 0.9 * n)
        for k, frac in zip(idx[1:], (1 / 3, 2 / 3, 1.0)):
            out[k] = kp[k] + frac * step
    return out


def solve_fingers(kin, pos, quat, fingers0, target_seq, weights, finger_reg=0.01, smooth=0.1):
    """Finger-only IK with fixed wrist poses (T,3)/(T,4) and per-frame targets (T,21,3)."""
    out = []
    prev = None
    for t in range(len(target_seq)):
        x0 = fingers0[t] if prev is None else prev
        x0 = np.clip(x0, kin.lo + 1e-9, kin.hi - 1e-9)

        def res(x, t=t, prev=prev):
            kp = kin.keypoints(pos[t], quat[t], x)
            r = [((kp - target_seq[t]) * weights[:, None]).ravel(), finger_reg * (x - fingers0[t])]
            if prev is not None:
                r.append(smooth * (x - prev))
            return np.concatenate(r)

        x = least_squares(res, x0, bounds=(kin.lo, kin.hi), method="trf", max_nfev=100).x
        prev = x
        out.append(x)
    return np.array(out)
