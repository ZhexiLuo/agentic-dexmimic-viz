"""Robot-hand forward kinematics and IK against the reference hand keypoints.

The task scene (read-only input) is loaded once with MuJoCo; the hand keypoints are the body
origins fixed by the benchmark keypoint map plus the wrist frame origin (the free pose joint).
"""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

# Keypoint bodies of the sharpa wave hand, benchmark order (wrist, then 4 per finger, base->tip).
FINGER_BODIES = {
    "thumb": ("{s}_thumb_MC", "{s}_thumb_PP", "{s}_thumb_DP", "{s}_thumb_fingertip"),
    "index": ("{s}_index_PP", "{s}_index_MP", "{s}_index_DP", "{s}_index_fingertip"),
    "middle": ("{s}_middle_PP", "{s}_middle_MP", "{s}_middle_DP", "{s}_middle_fingertip"),
    "ring": ("{s}_ring_PP", "{s}_ring_MP", "{s}_ring_DP", "{s}_ring_fingertip"),
    "pinky": ("{s}_pinky_PP", "{s}_pinky_MP", "{s}_pinky_DP", "{s}_pinky_fingertip"),
}
WRIST_BODY = "{s}_hand_C_MC"
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
FINGER_JOINTS = {
    "thumb": ("thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP"),
    "index": ("index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP"),
    "middle": ("middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP"),
    "ring": ("ring_MCP_FE", "ring_MCP_AA", "ring_PIP", "ring_DIP"),
    "pinky": ("pinky_CMC", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP"),
}


def kp_names(side="left"):
    names = [WRIST_BODY.format(s=side)]
    for f in FINGERS:
        names += [b.format(s=side) for b in FINGER_BODIES[f]]
    return names


def finger_joint_names(side="left"):
    out = []
    for f in FINGERS:
        out += ["%s_%s" % (side, j) for j in FINGER_JOINTS[f]]
    return out


class Hand:
    """MuJoCo kinematics of one hand in the task scene."""

    def __init__(self, scene_xml, side="left"):
        self.model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.side = side
        self.wrist = m.body(WRIST_BODY.format(s=side)).id
        self.bodies = [m.body(n).id for n in kp_names(side)]
        self.joint_names = finger_joint_names(side)
        self.qadr = np.array([m.joint(n).qposadr[0] for n in self.joint_names])
        self.dofadr = np.array([m.joint(n).dofadr[0] for n in self.joint_names])
        lim = [bool(m.joint(n).limited[0]) for n in self.joint_names]
        self.lo = np.array([m.joint(n).range[0] if l else -3.0 for n, l in zip(self.joint_names, lim)])
        self.hi = np.array([m.joint(n).range[1] if l else 3.0 for n, l in zip(self.joint_names, lim)])
        # Free joint of the wrist carriage (the pose joint).
        jn = "%s_wrist_joint" % side
        self.pose_qadr = int(m.joint(jn).qposadr[0])
        self.pose_dofadr = int(m.joint(jn).dofadr[0])
        self.nq = len(self.qadr)

    # -- kinematics -------------------------------------------------------
    def pose(self, q, pos=None, quat=None):
        """Write finger joints and the free wrist pose into MuJoCo qpos."""
        d = self.data
        d.qpos[self.qadr] = q
        if pos is not None:
            d.qpos[self.pose_qadr:self.pose_qadr + 3] = pos
        if quat is not None:
            d.qpos[self.pose_qadr + 3:self.pose_qadr + 7] = quat
        mujoco.mj_kinematics(self.model, d)
        return d

    def keypoints(self, q, pos, quat):
        d = self.pose(q, pos, quat)
        return d.xpos[self.bodies].copy()

    def keypoints_with_jac(self, q, pos, quat):
        """Keypoints (21,3) and their Jacobian w.r.t. (wrist pos, wrist rotvec, finger joints).

        The wrist pose acts rigidly on the whole hand, so its columns are exact and analytic:
        dp/dpos = I and dp/domega = -skew(p - pos).
        """
        d = self.pose(q, pos, quat)
        m = self.model
        mujoco.mj_comPos(m, d)
        kp = d.xpos[self.bodies].copy()
        jac = np.zeros((21, 3, 6 + self.nq))
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        for i, b in enumerate(self.bodies):
            mujoco.mj_jacBody(m, d, jp, jr, b)
            jac[i, :, 6:] = jp[:, self.dofadr]
            rel = kp[i] - pos
            sk = np.array([[0.0, -rel[2], rel[1]], [rel[2], 0.0, -rel[0]], [-rel[1], rel[0], 0.0]])
            jac[i, :, :3] = np.eye(3)
            jac[i, :, 3:6] = -sk
        return kp, jac


def quat_wxyz(rot):
    return rot.as_quat(scalar_first=True)


def clamp_norm(v, maxn):
    n = np.linalg.norm(v)
    return v if n <= maxn else v * (maxn / n)


def ik_frame(hand, target, q0, pos0, quat0, rot_prior=None, w_rot_prior=0.0,
             w_joint=0.0, q_prior=None, kp_weight=None, iters=40, step_cap=0.35, tol=1e-8,
             fixed_wrist=False):
    """Damped least squares IK of one frame: 21 keypoints, 6 wrist + nq finger DoF.

    kp_weight weighs each keypoint residual; q_prior (default zeros) is the joint regularization target.
    fixed_wrist keeps the wrist pose and solves only the fingers.
    """
    q = q0.copy()
    pos = np.array(pos0, dtype=float)
    rot = R.from_quat(quat0, scalar_first=True)
    n = 6 + hand.nq
    w = np.ones(21) if kp_weight is None else np.asarray(kp_weight, dtype=float)
    qp = np.zeros(hand.nq) if q_prior is None else q_prior
    lam = 1e-4 * np.eye(n)
    if fixed_wrist:
        lam[:6, :6] += 1e6 * np.eye(6)
    for _ in range(iters):
        kp, jac = hand.keypoints_with_jac(q, pos, quat_wxyz(rot))
        res = [((kp - target) * w[:, None]).reshape(-1)]
        blocks = [(jac * w[:, None, None]).reshape(-1, n)]
        if w_rot_prior > 0.0 and rot_prior is not None:
            rb = (rot_prior.inv() * rot).as_rotvec()
            res.append(w_rot_prior * rb)
            jb = np.zeros((3, n))
            jb[:, 3:6] = w_rot_prior * (rot_prior.inv()).as_matrix()
            blocks.append(jb)
        if w_joint > 0.0:
            res.append(w_joint * (q - qp))
            jj = np.zeros((hand.nq, n))
            jj[:, 6:] = w_joint * np.eye(hand.nq)
            blocks.append(jj)
        r = np.concatenate(res)
        j = np.vstack(blocks)
        cost = float(r @ r)
        if cost < tol:
            break
        dq = np.linalg.solve(j.T @ j + lam, -j.T @ r)
        dq = clamp_norm(dq, step_cap)
        pos = pos + dq[:3]
        rot = R.from_rotvec(dq[3:6]) * rot
        q = np.clip(q + dq[6:], hand.lo, hand.hi)
    kp = hand.keypoints(q, pos, quat_wxyz(rot))
    return q, pos, rot, float(np.mean(np.linalg.norm(kp - target, axis=1)))


def palm_align(hand, target, q):
    """Wrist pose aligning the robot palm points (wrist, thumb CMC, finger bases) to the target ones."""
    kp = hand.keypoints(q, np.zeros(3), np.array([1.0, 0, 0, 0]))
    P = [0, 1, 5, 9, 13, 17]
    A = kp[P] - kp[P].mean(0)
    B = target[P] - target[P].mean(0)
    U, S, Vt = np.linalg.svd(A.T @ B)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    rot = R.from_matrix((U @ D @ Vt).T)
    pos = target[P].mean(0) - rot.apply(kp[P].mean(0))
    return pos, rot


def errors(hand, target, q, pos, rot):
    kp = hand.keypoints(q, pos, quat_wxyz(rot))
    e = np.linalg.norm(kp - target, axis=1)
    return float(e.mean()), float(e[[4, 8, 12, 16, 20]].mean())


def solve_first(hand, target, n_starts=40, seed=0, kp_weight=None):
    """Multi-start IK of one frame; returns the best (q, pos, rot, mean error)."""
    rng = np.random.default_rng(seed)
    best = None
    for k in range(n_starts):
        q0 = np.zeros(hand.nq) if k == 0 else rng.uniform(hand.lo, hand.hi)
        q0 = np.clip(q0, hand.lo, hand.hi)
        pos, rot = palm_align(hand, target, q0)
        q, pos, rot, _ = ik_frame(hand, target, q0, pos, quat_wxyz(rot), w_joint=1e-3, kp_weight=kp_weight,
                                  iters=150)
        e = errors(hand, target, q, pos, rot)
        score = e[0] + e[1]
        if best is None or score < best[0]:
            best = (score, q, pos, rot, e)
    return best[1:]


# MANO-21 (raw order) -> benchmark order: wrist, then thumb/index/middle/ring/pinky, base->tip.
MANO_TO_BENCH = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
