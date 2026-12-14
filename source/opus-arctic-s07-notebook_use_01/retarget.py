"""Keypoint IK retargeting: MANO-21 human keypoints -> Sharpa Wave wrist pose + finger joints.

For every reference frame and hand, damped least squares over the free wrist (6 DoF) and 22 finger joints
minimises the weighted distance between the 21 benchmark keypoints of the robot hand (wrist frame origin and
finger body origins) and the human MANO-21 keypoints, warm-started from the previous frame.
"""

import numpy as np
import mujoco

FINGER_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
# MANO stores wrist, index, middle, pinky, ring, thumb joints, then five tips (thumb..pinky).
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
TIP_INDICES = (4, 8, 12, 16, 20)


class HandModel:
    """Index bookkeeping for one hand inside the task's MuJoCo scene."""

    def __init__(self, model, side):
        self.side = side
        self.wrist_joint = model.joint(f"{side}_wrist_joint")
        self.qadr = int(self.wrist_joint.qposadr[0])
        self.vadr = int(self.wrist_joint.dofadr[0])
        self.fingers = [j for j in range(model.njnt)
                        if model.joint(j).name.startswith(side + "_") and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        self.finger_names = [model.joint(j).name for j in self.fingers]
        self.finger_q = np.array([model.jnt_qposadr[j] for j in self.fingers])
        self.finger_v = np.array([model.jnt_dofadr[j] for j in self.fingers])
        self.lo = model.jnt_range[self.fingers, 0].copy()
        self.hi = model.jnt_range[self.fingers, 1].copy()
        self.bodies = [model.body(f"{side}_hand_C_MC").id] + [
            model.body(f"{side}_{b}").id for f in FINGER_BODIES.values() for b in f]
        self.dofs = np.concatenate([np.arange(self.vadr, self.vadr + 6), self.finger_v])


def keypoints(model, data, hand):
    return data.xpos[hand.bodies].copy()


def solve_frame(model, data, hand, target, weights, q_prev, iters=30, damping=1e-4, reg=None):
    """Damped Gauss-Newton on (wrist free joint, fingers) for one frame; returns the qpos slice values."""
    jacp = np.zeros((3, model.nv))
    n = len(hand.dofs)
    for _ in range(iters):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        res, rows = [], []
        for k, b in enumerate(hand.bodies):
            mujoco.mj_jacBody(model, data, jacp, None, b)
            w = weights[k]
            res.append(w * (target[k] - data.xpos[b]))
            rows.append(w * jacp[:, hand.dofs])
        r = np.concatenate(res)
        J = np.concatenate(rows)
        H = J.T @ J + damping * np.eye(n)
        g = J.T @ r
        if reg is not None:  # pull fingers toward the previous solution (smoothness)
            H[6:, 6:] += reg * np.eye(n - 6)
            g[6:] += reg * (q_prev - data.qpos[hand.finger_q])
        dq = np.linalg.solve(H, g)
        mujoco.mj_integratePos(model, data.qpos, _full(model, hand, dq), 1.0)
        data.qpos[hand.finger_q] = np.clip(data.qpos[hand.finger_q], hand.lo, hand.hi)
        if np.linalg.norm(dq) < 1e-6:
            break
    mujoco.mj_kinematics(model, data)
    return data.qpos[hand.qadr:hand.qadr + 7].copy(), data.qpos[hand.finger_q].copy()


def _full(model, hand, dq):
    v = np.zeros(model.nv)
    v[hand.dofs] = dq
    return v


def retarget(model, reference_keypoints, sides, tip_weight=2.0):
    """reference_keypoints: side -> (T,21,3) in benchmark order. Returns side -> (wrist (T,7), fingers (T,22))."""
    data = mujoco.MjData(model)
    out = {}
    for side in sides:
        hand = HandModel(model, side)
        ref = reference_keypoints[side]
        weights = np.ones(21)
        weights[0] = 3.0
        weights[list(TIP_INDICES)] = tip_weight
        T = len(ref)
        wrists, fingers = np.zeros((T, 7)), np.zeros((T, len(hand.fingers)))
        data.qpos[hand.qadr:hand.qadr + 3] = ref[0, 0]
        q_prev = np.clip(np.zeros(len(hand.fingers)), hand.lo, hand.hi)
        data.qpos[hand.finger_q] = q_prev
        for t in range(T):
            iters = 200 if t == 0 else 30
            w, f = solve_frame(model, data, hand, ref[t], weights, q_prev, iters=iters,
                               reg=None if t == 0 else 1e-4)
            wrists[t], fingers[t] = w, f
            q_prev = f
        out[side] = (wrists, fingers, hand.finger_names)
    return out


def evaluate_errors(model, sides, solution, reference_keypoints):
    """Per-frame mean keypoint / fingertip error of the kinematic solution."""
    data = mujoco.MjData(model)
    errs = {}
    for side in sides:
        hand = HandModel(model, side)
        wr, fi, _ = solution[side]
        ref = reference_keypoints[side]
        kp, tp = [], []
        for t in range(len(ref)):
            data.qpos[hand.qadr:hand.qadr + 7] = wr[t]
            data.qpos[hand.finger_q] = fi[t]
            mujoco.mj_kinematics(model, data)
            d = np.linalg.norm(data.xpos[hand.bodies] - ref[t], axis=1)
            kp.append(d.mean())
            tp.append(d[list(TIP_INDICES)].mean())
        errs[side] = (np.array(kp), np.array(tp))
    return errs


def _quat_mul(a, b):
    r = np.empty(4)
    mujoco.mju_mulQuat(r, a, b)
    return r


def _rotvec_quat(v):
    q = np.empty(4)
    mujoco.mju_axisAngle2Quat(q, v / (np.linalg.norm(v) + 1e-12), np.linalg.norm(v))
    return q if np.linalg.norm(v) > 1e-12 else np.array([1.0, 0, 0, 0])


def retarget_lsq(model, reference_keypoints, wrist_quats, sides, tip_weight=4.0, wrist_rot_reg=0.02,
                 smooth=0.02):
    """Bounded least squares per frame. x = [wrist position, wrist rotation vector (relative to the human wrist
    frame orientation), 22 finger joints]."""
    from scipy.optimize import least_squares
    data = mujoco.MjData(model)
    out = {}
    for side in sides:
        hand = HandModel(model, side)
        ref = reference_keypoints[side]
        weights = np.ones(21)
        weights[list(TIP_INDICES)] = tip_weight
        T = len(ref)
        nf = len(hand.fingers)
        lo = np.concatenate([[-np.inf] * 6, hand.lo])
        hi = np.concatenate([[np.inf] * 6, hand.hi])
        x = np.concatenate([ref[0, 0], np.zeros(3), np.clip(0.2 * np.ones(nf), hand.lo, hand.hi)])
        wrists, fingers = np.zeros((T, 7)), np.zeros((T, nf))
        for t in range(T):
            q0 = wrist_quats[side][t]
            x_prev = x.copy()

            def fk(x):
                data.qpos[hand.qadr:hand.qadr + 3] = x[:3]
                data.qpos[hand.qadr + 3:hand.qadr + 7] = _quat_mul(q0, _rotvec_quat(x[3:6]))
                data.qpos[hand.finger_q] = x[6:]
                mujoco.mj_kinematics(model, data)
                return data.xpos[hand.bodies]

            def residual(x):
                r = ((fk(x) - ref[t]) * weights[:, None]).ravel()
                extra = [wrist_rot_reg * x[3:6]]
                if t:
                    extra.append(smooth * (x[6:] - x_prev[6:]))
                    extra.append(smooth * 5 * (x[:3] - x_prev[:3]))
                return np.concatenate([r, *extra])
            if t:
                x[3:6] = x_prev[3:6]  # rotation offset carried over
            x = np.clip(x, lo + 1e-9, hi - 1e-9)
            res = least_squares(residual, x, bounds=(lo, hi), method="trf", x_scale=1.0,
                                max_nfev=400 if t == 0 else 60, diff_step=1e-6)
            x = res.x
            fk(x)
            wrists[t] = data.qpos[hand.qadr:hand.qadr + 7]
            fingers[t] = x[6:]
        out[side] = (wrists, fingers, hand.finger_names)
    return out


TIP_BODIES = ("thumb_fingertip", "index_fingertip", "middle_fingertip", "ring_fingertip", "pinky_fingertip")
TIP_OFFSETS = np.array([[0.001396, 0.0, 0.000319]] + [[0.003567, 0.0, -0.001245]] * 4)


def contact_targets(contacts, part_poses, depth=0.008, radius=0.025, ramp=0.01, smooth=9,
                    support_shift=0.0, support_window=(0, 0), com_local=None):
    """World pad targets (T,5,3) and weights (T,5) from human pad contacts with the object parts.

    support_shift: inside support_window (frames), contacts on a downward-facing face of the bottom part are slid
    this far along the face toward the centre of mass, so that supporting fingers carry the weight with a lever."""
    from scipy.ndimage import uniform_filter1d
    from scipy.spatial.transform import Rotation as Rot
    part, point, normal, dist = contacts["part"], contacts["point"], contacts["normal"], contacts["dist"]
    T = len(part)
    w = np.where(part >= 0, np.clip((radius - dist) / ramp, 0, 1), 0.0)
    w = uniform_filter1d(w, smooth, axis=0, mode="nearest")
    tgt = np.zeros((T, 5, 3))
    names = ("bottom", "top")
    for t in range(T):
        for k in range(5):
            if part[t, k] < 0:
                # keep the last valid target so the weight can fade out smoothly
                tgt[t, k] = tgt[t - 1, k] if t else 0
                continue
            pos, quat = part_poses[names[part[t, k]]]
            local = point[t, k] - depth * normal[t, k]
            a, b = support_window
            if support_shift > 0 and a <= t < b and part[t, k] == 0 and com_local is not None:
                up = Rot.from_quat(quat[t, [1, 2, 3, 0]]).inv().apply([0, 0, 1])
                if np.dot(normal[t, k], up) < -0.5:
                    edge = min(t - a, b - 1 - t, 6) / 6.0
                    v = com_local - point[t, k]
                    v = v - np.dot(v, normal[t, k]) * normal[t, k]
                    dist = np.linalg.norm(v)
                    if dist > 1e-6:
                        local = local + edge * min(support_shift, 0.6 * dist) * v / dist
            tgt[t, k] = Rot.from_quat(quat[t, [1, 2, 3, 0]]).apply(local) + pos[t]
    w[np.linalg.norm(tgt, axis=2) == 0] = 0
    return tgt, w


def retarget_contact(model, reference_keypoints, wrist_quats, sides, contact_tgts, tip_weight=4.0,
                     contact_weight=6.0, wrist_rot_reg=0.02, smooth=0.02):
    """Like retarget_lsq, plus pad-position residuals toward object contact targets."""
    from scipy.optimize import least_squares
    data = mujoco.MjData(model)
    out = {}
    for side in sides:
        hand = HandModel(model, side)
        tip_ids = [model.body(f"{side}_{b}").id for b in TIP_BODIES]
        ref = reference_keypoints[side]
        weights = np.ones(21)
        weights[list(TIP_INDICES)] = tip_weight
        T = len(ref)
        nf = len(hand.fingers)
        lo = np.concatenate([[-np.inf] * 6, hand.lo])
        hi = np.concatenate([[np.inf] * 6, hand.hi])
        x = np.concatenate([ref[0, 0], np.zeros(3), np.clip(0.2 * np.ones(nf), hand.lo, hand.hi)])
        wrists, fingers = np.zeros((T, 7)), np.zeros((T, nf))
        ctgt, cw = contact_tgts.get(side, (np.zeros((T, 5, 3)), np.zeros((T, 5))))
        for t in range(T):
            q0 = wrist_quats[side][t]
            x_prev = x.copy()

            def fk(x):
                data.qpos[hand.qadr:hand.qadr + 3] = x[:3]
                data.qpos[hand.qadr + 3:hand.qadr + 7] = _quat_mul(q0, _rotvec_quat(x[3:6]))
                data.qpos[hand.finger_q] = x[6:]
                mujoco.mj_kinematics(model, data)
                return data.xpos[hand.bodies]

            def residual(x):
                r = ((fk(x) - ref[t]) * weights[:, None]).ravel()
                pads = data.xpos[tip_ids] + np.einsum("kij,kj->ki", data.xmat[tip_ids].reshape(-1, 3, 3), TIP_OFFSETS)
                rc = ((pads - ctgt[t]) * (contact_weight * cw[t])[:, None]).ravel()
                extra = [rc, wrist_rot_reg * x[3:6]]
                if t:
                    extra.append(smooth * (x[6:] - x_prev[6:]))
                    extra.append(smooth * 5 * (x[:3] - x_prev[:3]))
                return np.concatenate([r, *extra])
            x = np.clip(x, lo + 1e-9, hi - 1e-9)
            res = least_squares(residual, x, bounds=(lo, hi), method="trf",
                                max_nfev=400 if t == 0 else 60, diff_step=1e-6)
            x = res.x
            fk(x)
            wrists[t] = data.qpos[hand.qadr:hand.qadr + 7]
            fingers[t] = x[6:]
        out[side] = (wrists, fingers, hand.finger_names)
    return out
