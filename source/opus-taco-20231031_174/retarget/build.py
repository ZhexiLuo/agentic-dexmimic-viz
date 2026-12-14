"""Retarget the MANO reference of one h2r task onto the vw_free_sharpa_wave hands.

The plan is a table of world wrist poses and finger joint angles on the 30 Hz reference grid; the online
controller replays it with feedback and never needs MuJoCo.
"""
import numpy as np
from scipy.spatial.transform import Rotation
import mujoco
from . import kin


def solve_fingers(hk, target, tips, pose, q0, *, iters=100, lam_prev=2e-3, w_key=(0.5, 1.2, 1.6, 1.6),
                  w_pad=0.0, max_step=0.12, floor_z=None, w_floor=300.0):
    """Damped Gauss-Newton IK of the 22 finger joints of one hand.

    Residuals: the 20 keypoint bodies against the MANO joints, optionally the five contact pads against the MANO
    fingertip vertices, and a one-sided table constraint keeping pads and distal phalanges above ``floor_z``.
    """
    q = np.clip(q0.copy(), hk.lo + 1e-4, hk.hi - 1e-4)
    Wk = np.repeat(np.array(w_key * len(kin.FINGERS)), 3)
    Wp = np.full(5 * 3, w_pad)
    eye = np.eye(len(q))
    for _ in range(iters):
        hk.forward(pose, q)
        e = (hk.keypoints() - target).reshape(-1)
        J = hk.keypoint_jacobian().reshape(-1, len(q))
        A = J.T @ (Wk[:, None] * J)
        b = -(J.T @ (Wk * e))
        if w_pad > 0:
            et = (hk.fingertips() - tips).reshape(-1)
            Jt = hk.tip_jacobian().reshape(-1, len(q))
            A = A + Jt.T @ (Wp[:, None] * Jt)
            b = b - Jt.T @ (Wp * et)
        if floor_z is not None:
            pf = hk.floor_points()
            ef = np.maximum(0.0, floor_z - pf[:, 2])
            Jf = hk.floor_jacobian()
            wf = np.full(len(pf), w_floor)
            A = A + Jf.T @ (wf[:, None] * Jf)
            b = b - Jf.T @ (wf * ef)
        A = A + lam_prev * eye
        dq = np.linalg.solve(A, b)
        n = float(np.linalg.norm(dq))
        if n > max_step:
            dq *= max_step / n
        q = np.clip(q + dq, hk.lo + 1e-4, hk.hi - 1e-4)
        if n < 1e-7:
            break
    hk.forward(pose, q)
    return q


def wrist_pose(side, mano_trans, mano_quat):
    """World wrist pose whose measurement frame matches the MANO wrist under the bench correspondence."""
    r = Rotation.from_quat(mano_quat, scalar_first=True) * Rotation.from_matrix(kin.MANO_AXES[side].T)
    return np.r_[np.asarray(mano_trans, dtype=float), r.as_quat(scalar_first=True)]


def retarget(task, model, *, sides=None, floor_z=0.7575, w_pad=0.0, w_key=(0.5, 1.2, 1.6, 8.0), iters=60):
    demo = task.demo
    sides = list(task.hand_sides if sides is None else sides)
    out = {}
    for side in sides:
        hk = kin.HandKinematics(model, task.robot.semantics, side)
        human = demo.hands[side].joints_m[:, kin.MANO_KEYPOINT_INDICES]
        tips = demo.hands[side].vertices_m[:, kin.MANO_TIP_VERTICES]
        quats = demo.hands[side].mano_quat[:, 0]
        frames = len(human)
        poses = np.stack([wrist_pose(side, human[f, 0], quats[f]) for f in range(frames)])
        q = np.zeros(len(hk.finger_joints))
        joints = np.zeros((frames, len(hk.finger_joints)))
        for f in range(frames):
            q = solve_fingers(hk, human[f, 1:], tips[f], poses[f], q, floor_z=floor_z, w_pad=w_pad, w_key=w_key, iters=iters)
            joints[f] = q
        keypoint_error, tip_error = [], []
        for f in range(frames):
            hk.forward(poses[f], joints[f])
            keypoint_error.append(np.linalg.norm(hk.keypoints() - human[f, 1:], axis=1).mean())
            tip_error.append(np.linalg.norm(hk.fingertips() - tips[f], axis=1).mean())
        out[side] = {"time_s": demo.time_s.copy(), "wrist": poses, "fingers": joints,
                     "joint_names": list(hk.finger_joints),
                     "keypoint_error_cm": 100 * np.array(keypoint_error),
                     "tip_error_cm": 100 * np.array(tip_error)}
    return out
