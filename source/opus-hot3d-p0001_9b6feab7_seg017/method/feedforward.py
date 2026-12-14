"""Inverse-dynamics feedforward for the free-wrist pose servo.

The bench's pose servo is F = kp (target - x) - kd v (absolute velocity damping), the same on orientation with the
shortest-arc rotation vector. To make the wrist follow a desired trajectory x_d(t), command
    target = x_d + (kd v_d + M a_d) / kp
where M is the wrist's 6x6 joint-space inertia (carriage + hand; the robot is gravity compensated).
"""

import numpy as np
import mujoco
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R


def wrist_inertia(model, qpos, joint_name):
    d = mujoco.MjData(model)
    d.qpos[:] = qpos
    mujoco.mj_forward(model, d)
    M = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, d, M)
    a = int(model.joint(joint_name).dofadr[0])
    return M[a:a + 6, a:a + 6]


def feedforward_wrist(pose, dt, servo, M, sigma=1.0, gain_v=1.0, gain_a=1.0):
    """pose (T,7) desired [xyz, wxyz] -> commanded pose (T,7)."""
    p = gaussian_filter1d(pose[:, :3], sigma, axis=0, mode="nearest") if sigma > 0 else pose[:, :3].copy()
    v = np.gradient(p, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    rot = R.from_quat(pose[:, 3:], scalar_first=True)
    # world angular velocity from consecutive rotations
    rv = (rot[1:] * rot[:-1].inv()).as_rotvec() / dt
    w = np.vstack([rv[:1], 0.5 * (rv[1:] + rv[:-1]), rv[-1:]])
    if sigma > 0:
        w = gaussian_filter1d(w, sigma, axis=0, mode="nearest")
    al = np.gradient(w, dt, axis=0)
    m_lin = M[:3, :3]
    # free-joint angular dofs are in the body frame; express inertia in world per frame
    I_body = M[3:, 3:]
    out = pose.copy()
    out[:, :3] = pose[:, :3] + (servo["kd_translation"] * gain_v * v + gain_a * a @ m_lin.T) / servo["kp_translation"]
    for t in range(len(pose)):
        Rm = rot[t].as_matrix()
        I_w = Rm @ I_body @ Rm.T
        tau = servo["kd_rotation"] * gain_v * w[t] + gain_a * I_w @ al[t]
        dr = tau / servo["kp_rotation"]
        out[t, 3:] = (R.from_rotvec(dr) * rot[t]).as_quat(scalar_first=True)
    return out
