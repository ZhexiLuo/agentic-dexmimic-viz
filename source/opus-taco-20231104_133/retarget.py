"""Reference-driven retargeting of a human MANO hand demo onto the vw_free SHARPA hand.

The method has three parts:
  * ``Kinematics`` -- forward kinematics and Jacobians of the robot hand chain (MuJoCo, kinematics only);
  * ``build_plan`` -- per-frame IK of the 22 finger joints against the 21 benchmark hand keypoints, plus the
    wrist pose straight from the MANO wrist of the demo, resampled on the control clock;
  * ``Controller`` -- per-tick playback of that plan with a servo model (lead + state feedback) and per-tick
    joint targets on the bench's socket protocol.
"""

import json
import numpy as np
import mujoco

# The benchmark's MANO-21 order: wrist, then thumb/index/middle/ring/pinky with four points each.
# The demo stores 16 MANO joints in native order followed by five fingertips; this index list
# reproduces ``h2r_bench.evaluation.specification.MANO_KEYPOINT_INDICES``.
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
# MANO wrist axes expressed in the robot wrist measurement frame (conf/evaluation/hands/sharpa_wave/correspondence.yaml).
MANO_AXES_IN_WRIST_FRAME = {
    "right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
    "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float),
}
# Keypoint bodies per hand model (conf/evaluation/hands/sharpa_wave/keypoints.yaml), in correspondence order:
# wrist frame first (not listed), then thumb/index/middle/ring/pinky with four bodies each.
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
WRIST_KEYPOINTS = {"thumb": ("MC", "PP", "DP", "fingertip")}
FINGER_KEYPOINT_SUFFIX = {"thumb": ("MC", "PP", "DP", "fingertip"),
                          "index": ("PP", "MP", "DP", "fingertip"),
                          "middle": ("PP", "MP", "DP", "fingertip"),
                          "ring": ("PP", "MP", "DP", "fingertip"),
                          "pinky": ("PP", "MP", "DP", "fingertip")}


def keypoint_body_names(side):
    return [f"{side}_{finger}_{suffix}" for finger in FINGERS for suffix in FINGER_KEYPOINT_SUFFIX[finger]]


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return q


def quat_mul(a, b):
    return np.r_[a[0] * b[0] - a[1:] @ b[1:], a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:])]


def quat_conj(q):
    return np.r_[q[0], -np.asarray(q[1:])]


def quat_rotvec(q):
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    n = np.linalg.norm(q[1:])
    return 2 * np.arctan2(n, q[0]) * q[1:] / n if n > 1e-12 else np.zeros(3)


def rotvec_quat(v):
    a = np.linalg.norm(v)
    if a < 1e-12:
        return np.array([1.0, 0, 0, 0])
    return np.r_[np.cos(a / 2), np.sin(a / 2) * np.asarray(v) / a]


def slerp(q0, q1, u):
    q0 = np.asarray(q0, float) / np.linalg.norm(q0)
    q1 = np.asarray(q1, float) / np.linalg.norm(q1)
    if q0 @ q1 < 0:
        q1 = -q1
    c = np.clip(q0 @ q1, -1, 1)
    ang = np.arccos(c)
    if ang < 1e-9:
        out = q0 + u * (q1 - q0)
        return out / np.linalg.norm(out)
    s = np.sin(ang)
    return (np.sin((1 - u) * ang) * q0 + np.sin(u * ang) * q1) / s


class Kinematics:
    """FK and Jacobians of both hand chains on the robot's own kinematics model."""

    def __init__(self, robot_xml, hand_sides):
        self.model = mujoco.MjModel.from_xml_path(str(robot_xml))
        self.data = mujoco.MjData(self.model)
        self.hands = {}
        for side in hand_sides:
            jid = self.model.joint(f"{side}_wrist_joint").id
            fingers = [self.model.joint(i).name for i in range(self.model.njnt)
                       if self.model.joint(i).name.startswith(f"{side}_")
                       and self.model.joint(i).name != f"{side}_wrist_joint"]
            body_names = keypoint_body_names(side)
            ids = [self.model.body(n).id for n in body_names]
            self.hands[side] = dict(
                qadr=int(self.model.jnt_qposadr[jid]), dadr=int(self.model.jnt_dofadr[jid]),
                fingers=fingers,
                qadr_f=np.array([int(self.model.jnt_qposadr[self.model.joint(n).id]) for n in fingers]),
                dadr_f=np.array([int(self.model.jnt_dofadr[self.model.joint(n).id]) for n in fingers]),
                lo=np.array([self.model.jnt_range[self.model.joint(n).id][0] for n in fingers]),
                hi=np.array([self.model.jnt_range[self.model.joint(n).id][1] for n in fingers]),
                body_ids=ids,
                wrist_id=self.model.body(f"{side}_hand_C_MC").id,
            )
            self.hands[side]["body_names"] = body_names

    def set_state(self, side, wrist_pose, q):
        h = self.hands[side]
        d = self.data
        d.qpos[h["qadr"]:h["qadr"] + 7] = wrist_pose
        d.qpos[h["qadr_f"]] = q

    def keypoints(self, side, wrist_pose, q):
        self.set_state(side, wrist_pose, q)
        mujoco.mj_kinematics(self.model, self.data)
        h = self.hands[side]
        return np.array([self.data.xpos[i] for i in h["body_ids"]]), self.data.xpos[h["wrist_id"]].copy()

    def jacobian(self, side):
        h = self.hands[side]
        mujoco.mj_comPos(self.model, self.data)
        jp = np.zeros((3, self.model.nv))
        jr = np.zeros((3, self.model.nv))
        out = []
        for i in h["body_ids"]:
            mujoco.mj_jacBody(self.model, self.data, jp, jr, i)
            out.append(jp[:, h["dadr_f"]].copy())
        return np.array(out)

    def solve(self, side, target_finger_points, wrist_pose, q0, *, iters=30, lam=1e-3, w_reg=2e-3, tip_weight=1.0):
        """Gauss-Newton IK of the 22 finger joints against 20 finger keypoint positions."""
        h = self.hands[side]
        q = np.clip(np.asarray(q0, float), h["lo"], h["hi"])
        best_cost, best_q = np.inf, q.copy()
        n = len(q)
        w = np.ones(len(target_finger_points))
        w[[3, 7, 11, 15, 19]] = tip_weight      # fingertip rows of the 20 finger keypoints
        sw = np.repeat(np.sqrt(w), 3)
        for _ in range(iters):
            kp, _ = self.keypoints(side, wrist_pose, q)
            r = kp - target_finger_points
            cost = np.linalg.norm(r, axis=1).mean()
            if cost < best_cost:
                best_cost, best_q = cost, q.copy()
            J = self.jacobian(side).reshape(-1, n) * sw[:, None]
            r = r.ravel() * sw
            A = np.vstack([J, np.sqrt(w_reg) * np.eye(n)])
            b = np.r_[-r, -np.sqrt(w_reg) * (q - q0)]
            dq = np.linalg.solve(A.T @ A + lam * np.eye(n), A.T @ b)
            q = np.clip(q + 0.8 * dq, h["lo"], h["hi"])
        kp, _ = self.keypoints(side, wrist_pose, q)
        cost = np.linalg.norm(kp - target_finger_points, axis=1).mean()
        if cost < best_cost:
            best_cost, best_q = cost, q.copy()
        return best_q, best_cost


def solve_full(kin, side, target21, wrist_pose0, q0, *, wrist_ref=None, iters=40, lam=1e-3, w_reg=2e-3,
               w_pos=30.0, w_rot=0.3, tip_weight=1.0):
    """Joint IK of the 6-DoF wrist pose and the 22 finger joints against all 21 hand keypoints.

    The wrist keypoint is the wrist body origin.  `w_pos` (per m^2) and `w_rot` (per rad^2) regularize the
    wrist towards `wrist_ref` (the human wrist), so the solution leaves it only where the robot hand's
    larger proportions demand it.
    """
    m, d = kin.model, kin.data
    h = kin.hands[side]
    qa, da = h["qadr"], h["dadr"]
    wrist_ref = np.asarray(wrist_pose0 if wrist_ref is None else wrist_ref, float)
    pose = np.asarray(wrist_pose0, float).copy()
    q = np.clip(np.asarray(q0, float), h["lo"], h["hi"])
    nf = len(q)
    cols = np.r_[np.arange(da, da + 6), h["dadr_f"]]
    w = np.ones(21)
    w[[4, 8, 12, 16, 20]] = tip_weight
    sw = np.repeat(np.sqrt(w), 3)
    best = (np.inf, pose.copy(), q.copy())
    jp = np.zeros((3, m.nv))
    jr = np.zeros((3, m.nv))
    for _ in range(iters):
        kin.set_state(side, pose, q)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        ids = [h["wrist_id"]] + list(h["body_ids"])
        pts = np.array([d.xpos[i] for i in ids])
        r = pts - target21
        cost = np.linalg.norm(r, axis=1).mean()
        if cost < best[0]:
            best = (cost, pose.copy(), q.copy())
        J = []
        for i in ids:
            mujoco.mj_jacBody(m, d, jp, jr, i)
            J.append(jp[:, cols].copy())
        J = np.vstack(J) * sw[:, None]
        rr = r.ravel() * sw
        # regularizers: wrist position / rotation towards the human wrist, fingers towards q0
        dp = pose[:3] - wrist_ref[:3]
        drot = quat_rotvec(quat_mul(quat_conj(wrist_ref[3:]), pose[3:]))
        n = 6 + nf
        Areg = np.zeros((n, n))
        Areg[0:3, 0:3] = np.sqrt(w_pos) * np.eye(3)
        Areg[3:6, 3:6] = np.sqrt(w_rot) * np.eye(3)
        Areg[6:, 6:] = np.sqrt(w_reg) * np.eye(nf)
        breg = -np.r_[np.sqrt(w_pos) * dp, np.sqrt(w_rot) * drot, np.sqrt(w_reg) * (q - q0)]
        A = np.vstack([J, Areg])
        b = np.r_[-rr, breg]
        dx = np.linalg.solve(A.T @ A + lam * np.eye(n), A.T @ b)
        dx *= 0.8
        pose[:3] += dx[:3]
        pose[3:] = quat_mul(pose[3:], rotvec_quat(dx[3:6]))
        pose[3:] /= np.linalg.norm(pose[3:])
        q = np.clip(q + dx[6:], h["lo"], h["hi"])
    kin.set_state(side, pose, q)
    mujoco.mj_kinematics(m, d)
    pts = np.array([d.xpos[i] for i in [h["wrist_id"]] + list(h["body_ids"])])
    cost = np.linalg.norm(pts - target21, axis=1).mean()
    if cost < best[0]:
        best = (cost, pose.copy(), q.copy())
    return best[1], best[2], best[0]
