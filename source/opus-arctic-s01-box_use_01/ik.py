"""Keypoint inverse kinematics: fit the robot hand (free wrist + 22 finger joints) to the MANO-21 reference.

The robot keypoints are the ones the benchmark scores (wrist frame origin + 4 body origins per finger, see
conf/evaluation/hands/sharpa_wave/keypoints.yaml); the targets are the demo's MANO joints reordered to
wrist, thumb, index, middle, ring, pinky.  Solved per frame with damped Gauss-Newton on MuJoCo Jacobians,
warm-started from the previous frame.
"""
import numpy as np
import mujoco

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
KEYBODIES = {"thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
             "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
             "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
             "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
             "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"]}
# MANO stores wrist, index, middle, pinky, ring, thumb joints, then five tips (thumb..little).
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
TIP_IDX = (4, 8, 12, 16, 20)


class HandModel:
    def __init__(self, model, side, finger_joints):
        self.m, self.side = model, side
        self.d = mujoco.MjData(model)
        self.wrist_joint = model.joint(f"{side}_wrist_joint")
        self.qadr = model.jnt_qposadr[self.wrist_joint.id]
        self.dadr = model.jnt_dofadr[self.wrist_joint.id]
        self.fj = [model.joint(n) for n in finger_joints]
        self.fq = np.array([model.jnt_qposadr[j.id] for j in self.fj])
        self.fd = np.array([model.jnt_dofadr[j.id] for j in self.fj])
        self.lo = np.array([model.jnt_range[j.id][0] for j in self.fj])
        self.hi = np.array([model.jnt_range[j.id][1] for j in self.fj])
        self.bodies = [model.body(f"{side}_hand_C_MC").id] + [
            model.body(f"{side}_{b}").id for f in FINGERS for b in KEYBODIES[f]]
        self.dofs = np.concatenate([np.arange(self.dadr, self.dadr + 6), self.fd])

    def set(self, wpos, wquat, fq):
        self.d.qpos[self.qadr:self.qadr + 3] = wpos
        self.d.qpos[self.qadr + 3:self.qadr + 7] = wquat
        self.d.qpos[self.fq] = fq

    def keypoints(self):
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.bodies].copy()

    def jac(self):
        mujoco.mj_comPos(self.m, self.d)
        J = np.zeros((len(self.bodies) * 3, len(self.dofs)))
        jp = np.zeros((3, self.m.nv))
        for k, b in enumerate(self.bodies):
            mujoco.mj_jac(self.m, self.d, jp, None, self.d.xpos[b], b)
            J[3 * k:3 * k + 3] = jp[:, self.dofs]
        return J


def quat_mul(a, b):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, a, b)
    return out


def integrate(wpos, wquat, fq, dx):
    wpos = wpos + dx[:3]
    # free-joint angular velocity is in the body (local) frame
    q = wquat.copy()
    mujoco.mju_quatIntegrate(q, dx[3:6], 1.0)
    q /= np.linalg.norm(q)
    return wpos, q, fq + dx[6:]


def solve_frame(hm, target, wpos, wquat, fq, prev_fq=None, iters=30, weights=None, reg=1e-3, reg_prev=0.0):
    w = np.ones(21) if weights is None else weights
    W = np.repeat(w, 3)
    for _ in range(iters):
        hm.set(wpos, wquat, fq)
        kp = hm.keypoints()
        err = (target - kp).reshape(-1)
        J = hm.jac()
        A = J.T @ (W[:, None] * J)
        g = J.T @ (W * err)
        lam = reg * np.ones(len(hm.dofs))
        lam[:3] *= 0.01
        if prev_fq is not None and reg_prev > 0:
            A[6:, 6:] += reg_prev * np.eye(len(fq))
            g[6:] += reg_prev * (prev_fq - fq)
        dx = np.linalg.solve(A + np.diag(lam), g)
        n = np.linalg.norm(dx)
        if n > 0.3:
            dx *= 0.3 / n
        wpos, wquat, fq = integrate(wpos, wquat, fq, dx)
        fq = np.clip(fq, hm.lo, hm.hi)
        if n < 1e-6:
            break
    hm.set(wpos, wquat, fq)
    kp = hm.keypoints()
    return wpos, wquat, fq, kp


def mano_to_wrist_quat(mano_quat0, side):
    """MANO wrist rotation (wxyz) -> robot wrist frame rotation, via the bench correspondence axes."""
    from scipy.spatial.transform import Rotation as R
    axes = {"right": [[0, -1, 0], [0, 0, 1], [-1, 0, 0]], "left": [[0, -1, 0], [0, 0, -1], [1, 0, 0]]}[side]
    # columns = MANO axes expressed in wrist frame: R_mano = R_wrist @ C  ->  R_wrist = R_mano @ C^T
    C = np.array(axes, dtype=float)
    Rm = R.from_quat(mano_quat0, scalar_first=True).as_matrix()
    q = R.from_matrix(Rm @ C.T).as_quat(scalar_first=True)
    return q


def retarget(model, demo_arrays, side, finger_joints, weights=None):
    hm = HandModel(model, side, finger_joints)
    J = np.asarray(demo_arrays[f"{side}_joints_m"])[:, MANO_KEYPOINT_INDICES]
    mq = np.asarray(demo_arrays[f"{side}_mano_quat"])
    T = len(J)
    W = np.empty((T, 7))
    F = np.empty((T, len(finger_joints)))
    K = np.empty((T, 21, 3))
    wpos = J[0, 0].copy()
    wquat = mano_to_wrist_quat(mq[0, 0] if mq.ndim == 3 else mq[0], side)
    fq = np.clip(np.zeros(len(finger_joints)), hm.lo, hm.hi)
    if weights is None:
        weights = np.ones(21)
        weights[list(TIP_IDX)] = 3.0
        weights[0] = 2.0
    for t in range(T):
        iters = 200 if t == 0 else 25
        wpos, wquat, fq, kp = solve_frame(hm, J[t], wpos, wquat, fq, prev_fq=fq.copy(), iters=iters,
                                          weights=weights, reg_prev=1e-4)
        W[t, :3], W[t, 3:], F[t], K[t] = wpos, wquat, fq, kp
    err = np.linalg.norm(K - J, axis=-1)
    return W, F, K, err
