"""Closed-loop object feedback through the free wrist.

Treats the grasped object as (approximately) rigidly attached to the hand. When the observed object pose deviates
from the reference, the wrist target is moved by a fraction of the inverse deviation, pivoting about the observed
object centre, so a held object is pushed back towards its reference pose. The correction is saturated
(rotation and translation) to stay inside the hand-keypoint tracking budget; an optional integral term removes
steady offsets.
"""

import numpy as np
import mujoco


def _mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def _quat(m):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(m, float).reshape(9))
    return q / np.linalg.norm(q)


def _log(m):
    q = _quat(m)
    if q[0] < 0:
        q = -q
    s = np.linalg.norm(q[1:])
    return np.zeros(3) if s < 1e-12 else 2 * np.arctan2(s, q[0]) * q[1:] / s


def _exp(v):
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def _clip(v, n):
    L = np.linalg.norm(v)
    return v if L <= n else v * (n / L)


class ObjectFeedback:
    def __init__(self, cfg, t_ref, ref_p, ref_q):
        self.cfg, self.t, self.p, self.q = cfg, t_ref, ref_p, ref_q
        self.int_rot = np.zeros(3)
        self.int_pos = np.zeros(3)

    def reference(self, time_s):
        t = min(max(time_s, self.t[0]), self.t[-1])
        i = min(int(np.searchsorted(self.t, t, side="right")) - 1, len(self.t) - 2)
        a = (t - self.t[i]) / (self.t[i + 1] - self.t[i])
        p = (1 - a) * self.p[i] + a * self.p[i + 1]
        q0, q1 = self.q[i], self.q[i + 1]
        if np.dot(q0, q1) < 0:
            q1 = -q1
        q = (1 - a) * q0 + a * q1
        return p, q / np.linalg.norm(q)

    def apply(self, time_s, obs, targets, wrist_names):
        c = self.cfg
        p_a, q_a = np.asarray(obs[:3]), np.asarray(obs[3:7])
        p_r, q_r = self.reference(time_s)
        R_a, R_r = _mat(q_a), _mat(q_r)
        e_rot = _log(R_r @ R_a.T)          # world rotation taking actual -> reference
        e_pos = p_r - p_a
        dt = 1.0 / c["control_hz"]
        max_r = np.radians(c["fb_max_rot_deg"])
        self.int_rot = _clip(self.int_rot + c["fb_ki"] * e_rot * dt, max_r)
        self.int_pos = _clip(self.int_pos + c["fb_ki"] * e_pos * dt, c["fb_max_trans_m"])
        v = _clip(c["fb_gain"] * e_rot + self.int_rot, max_r)
        dp = _clip(c.get("fb_pos_gain", c["fb_gain"]) * e_pos + self.int_pos, c["fb_max_trans_m"])
        Rc = _exp(v)
        for name in wrist_names:
            w = targets[name]
            wp, wq = np.asarray(w[:3]), np.asarray(w[3:7])
            new_p = Rc @ (wp - p_a) + p_a + dp
            new_q = _quat(Rc @ _mat(wq))
            targets[name] = [float(x) for x in new_p] + [float(x) for x in new_q]


class OnlineGraspIK:
    """Per-step fingertip re-targeting relative to the observed object pose.

    Reference fingertip positions are expressed in the reference object frame and mapped into the observed object
    frame; tips within `contact_m` of the observed cuboid surface are pushed `squeeze_m` inside it. The finger
    joints (wrist fixed to its planned pose) are then re-solved with a few IK iterations starting from the plan.
    The blend `obj_rel_alpha` mixes the object-relative and the world-frame reference tip targets.
    """

    def __init__(self, model, solver, demo, side, half, cfg):
        from grasp import TIP_SLOTS, closest_on_box
        from retarget import MANO_INDICES, wrist_target_rotation
        self.m, self.sv, self.cfg, self.half = model, solver, cfg, half
        self.kp = demo.hands[side].joints_m[:, MANO_INDICES]
        self.tips, self.closest = TIP_SLOTS, closest_on_box
        self.side = side
        self.Rw = [wrist_target_rotation(q, side) for q in demo.hands[side].mano_quat[:, 0]]
        self.t = np.asarray(demo.time_s, float)
        part = demo.part_order[0]
        p, q = demo.part_pose(part)
        self.p, self.q = np.asarray(p), np.asarray(q)

    def apply(self, time_s, obs, qpos_plan, targets):
        c = self.cfg
        i = int(np.clip(round(time_s * 30.0), 0, len(self.t) - 1))
        p_a, R_a = np.asarray(obs[:3]), _mat(obs[3:7])
        p_r, R_r = self.p[i], _mat(self.q[i])
        kp = self.kp[i].copy()
        w = np.ones(21)
        a = c["obj_rel_alpha"]
        for s in self.tips:
            local = R_r.T @ (kp[s] - p_r)
            rel_world = p_a + R_a @ local
            tgt = (1 - a) * kp[s] + a * rel_world
            loc_a = R_a.T @ (tgt - p_a)
            cp, n, dist = self.closest(loc_a, self.half)
            if dist < c.get("online_contact_m", 0.015) and c.get("online_squeeze_m", 0.0) > 0:
                tgt = p_a + R_a @ (cp - n * c["online_squeeze_m"])
            shift = _clip(tgt - kp[s], c.get("max_tip_shift_m", 0.02))
            kp[s] = kp[s] + shift
            w[s] = c.get("tip_weight", 3.0)
        # fingers only: freeze the wrist by giving keypoints relative to the planned wrist
        q = self.sv.solve(qpos_plan, kp, self.Rw[i], iters=c.get("online_iters", 6), kp_weights=w,
                          freeze_wrist=True)
        for j, adr in zip(self.sv.finger_joints, self.sv.fq):
            targets[j.name] = float(q[adr])
