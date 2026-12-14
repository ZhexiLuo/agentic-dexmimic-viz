"""Penetration-aware retargeting IK.

Per hand and frame: damped least squares on
  * the 21 hand keypoints (wrist frame + 20 finger body origins) matched to the demo's MANO-21 joints,
  * a weak wrist-orientation prior from the MANO global orientation under the bench wrist correspondence,
  * a *band* constraint on every contacting fingertip pad: its signed distance to the reference object surface
    must lie in [depth_min, depth_max] (never deep inside, never floating away),
  * optional finger regularisation towards a reference shape.

The band is what makes a grasp physically realisable: the demo's MANO joints sit up to 3 cm inside the object,
so replaying them exactly would drive the robot pads through the object.
"""

import numpy as np
import mujoco

from retarget_ik import (HandModel, mano_targets, mano_wrist_rotation, mat_to_quat, quat_to_mat, mat_to_quat,
                         FINGERS, PAD_POINTS)
from probe_model import ProbeWorld, SHAFT_BODY


class IkConfig:
    def __init__(self, keypoint_weights=None, wrist_rot_w=0.05, depth_min=-0.003, depth_max=0.001,
                 contact_w=1.5, contact_slack=0.012, damping=1e-3, reg_w=0.0, per_side=None,
                 depth_out=0.003, shaft_out=0.002, shaft_w=1.0):
        self.kp = np.ones(21) if keypoint_weights is None else np.asarray(keypoint_weights, float)
        self.kp[0] = max(self.kp[0], 3.0)
        self.kp[[4, 8, 12, 16, 20]] = np.maximum(self.kp[[4, 8, 12, 16, 20]], 2.0)
        self.wrist_rot_w = wrist_rot_w
        self.depth_min, self.depth_max = depth_min, depth_max
        self.contact_w, self.contact_slack = contact_w, contact_slack
        self.damping, self.reg_w = damping, reg_w
        self.depth_out, self.shaft_out, self.shaft_w = depth_out, shaft_out, shaft_w
        self.per_side = per_side or {}  # side -> dict(depth_min=..., depth_max=..., contact_w=...)


def _rotvec(q):
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


class Retargeter:
    def __init__(self, task, cfg=None):
        self.task, self.cfg = task, cfg or IkConfig()
        self.pw = ProbeWorld(task.scene_xml)
        self.model = self.pw.model
        self.data = self.pw.data
        self.hands = {s: HandModel(self.model, s) for s in task.hand_sides}

    def solve_hand(self, side, target, wrist_rot, iters, x0, contact_parts=None, object_poses=None,
                   contact_flags=None, fingers_only=None):
        """One frame of IK for one hand. contact_flags: per-finger 0..1 weight, None disables the band."""
        cfg = self.cfg
        band = dict(depth_min=cfg.depth_min, depth_max=cfg.depth_max, contact_w=cfg.contact_w,
                    depth_out=cfg.depth_out, shaft_out=cfg.shaft_out, shaft_w=cfg.shaft_w)
        band.update(cfg.per_side.get(side, {}))
        hm = self.hands[side]
        m, d = self.model, self.data
        x = x0.copy()
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        nd = len(hm.dofs)
        for _ in range(iters):
            hm.set(d, x)
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rows, res = [], []
            for k, b in enumerate(hm.kp_bodies):
                if cfg.kp[k] <= 0:
                    continue
                mujoco.mj_jacBody(m, d, jacp, jacr, b)
                rows.append(cfg.kp[k] * jacp[:, hm.dofs])
                res.append(cfg.kp[k] * (target[k] - d.xpos[b]))
            if wrist_rot is not None and cfg.wrist_rot_w > 0:
                mujoco.mj_jacBody(m, d, jacp, jacr, hm.wrist)
                R = d.xmat[hm.wrist].reshape(3, 3)
                v = _rotvec(mat_to_quat(wrist_rot @ R.T))
                rows.append(cfg.wrist_rot_w * jacr[:, hm.dofs])
                res.append(cfg.wrist_rot_w * v)
            if object_poses and contact_parts is not None:
                pads, shafts = self.pw.points(hm, x)
                dist, normals = self.pw.clearance(pads, object_poses, contact_parts, kind="pad")
                sdist, snormals = self.pw.clearance(shafts, object_poses, contact_parts, kind="shaft")
                for f in range(5):
                    w = None if contact_flags is None else float(contact_flags[f])
                    if w is not None and w >= 0.5 and dist[f] < cfg.contact_slack:
                        des, weight = band["depth_min"], band["contact_w"] * w   # press into the surface
                    elif dist[f] < band["depth_out"]:
                        des, weight = band["depth_out"], band["contact_w"]       # never deeper than the margin
                    else:
                        weight = 0.0
                    if weight > 0:
                        err = des - dist[f]
                        if abs(err) >= 5e-4:
                            n = normals[f]
                            if not np.any(n):
                                n = pads[f] - np.mean(target[[4, 8, 12, 16, 20]], axis=0)
                                n = n / (np.linalg.norm(n) + 1e-9)
                            mujoco.mj_jac(m, d, jacp, jacr, pads[f], hm.tip_bodies[f])
                            rows.append(weight * (n @ jacp[:, hm.dofs])[None, :])
                            res.append(np.array([weight * err]))
                    if sdist[f] < band["shaft_out"]:
                        err = band["shaft_out"] - sdist[f]
                        n = snormals[f]
                        if np.any(n):
                            body = m.body(f"{side}_{SHAFT_BODY[FINGERS[f]]}").id
                            mujoco.mj_jac(m, d, jacp, jacr, shafts[f], body)
                            rows.append(band["shaft_w"] * (n @ jacp[:, hm.dofs])[None, :])
                            res.append(np.array([band["shaft_w"] * err]))
            if fingers_only is not None and cfg.reg_w > 0:
                J = np.zeros((len(hm.fd), nd))
                J[:, 6:] = np.eye(len(hm.fd))
                rows.append(cfg.reg_w * J)
                res.append(cfg.reg_w * (fingers_only - x[7:]))
            J = np.vstack(rows)
            r = np.concatenate(res)
            dq = np.linalg.solve(J.T @ J + cfg.damping * np.eye(nd), J.T @ r)
            qpos = np.zeros(m.nq)
            qpos[hm.qadr:hm.qadr + 7] = x[:7]
            dqf = np.zeros(m.nv)
            dqf[hm.dadr:hm.dadr + 6] = dq[:6]
            mujoco.mj_integratePos(m, qpos, dqf, 1.0)
            x[:7] = qpos[hm.qadr:hm.qadr + 7]
            x[7:] = np.clip(x[7:] + dq[6:], hm.lo, hm.hi)
            if np.linalg.norm(dq) < 1e-6:
                break
        hm.set(d, x)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        return x


def retarget_sequence(task, cfg=None, contact_maps=None, smooth=1, passes=1, verbose=False, press_gates=None):
    """IK every task hand through the whole demo; returns side -> (T, 29) [pos, quat, 22 finger joints]."""
    cfg = cfg or IkConfig()
    rt = Retargeter(task, cfg)
    demo = task.demo
    X = {}
    for side in task.hand_sides:
        hm = rt.hands[side]
        tg = mano_targets(demo, side)
        Rp = mano_wrist_rotation(demo, side)
        cm = contact_maps[side] if contact_maps else None
        flags = cm.flags() if cm is not None else None
        if flags is not None and press_gates is not None and side in press_gates:
            flags = flags * press_gates[side]
        x = np.r_[tg[0, 0], mat_to_quat(Rp[0]), np.clip(np.zeros(len(hm.fq)), hm.lo, hm.hi)]
        out = []
        for _ in range(passes):  # a second pass smooths warm-start artefacts
            for t in range(len(tg)):
                poses = {p: np.r_[demo.part_pose(p)[0][t], demo.part_pose(p)[1][t]] for p in demo.part_order}
                x = rt.solve_hand(side, tg[t], Rp[t], iters=80 if (t == 0) else 25, x0=x,
                                  contact_parts=list(demo.part_order), object_poses=poses,
                                  contact_flags=None if flags is None else flags[t])
                out.append(x.copy())
        if smooth > 1:
            out = _smooth(np.array(out), smooth)
        X[side] = np.array(out)
    return X


def _smooth(a, width):
    k = np.ones(width) / width
    pad = (width // 2, width - 1 - width // 2)
    out = np.stack([np.convolve(np.pad(c, pad, mode="edge"), k, "valid") for c in a.T], 1)
    out[:, 3:7] /= np.linalg.norm(out[:, 3:7], axis=1, keepdims=True)
    return out
