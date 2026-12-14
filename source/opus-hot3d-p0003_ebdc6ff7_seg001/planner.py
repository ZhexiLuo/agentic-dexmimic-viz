"""Plan construction: keypoint IK for both hands plus wrist pose-servo feedforward."""

import numpy as np
import mujoco

from retarget import retarget_hand

def servo_feedforward(t, P, Q, servo, mass, inertia, sigma=1.0):
    """Wrist pose commands that pre-compensate the pose servo F = kp (x_cmd - x) - kd v.

    Solving for x_cmd with the reference motion gives x_cmd = x + (kd v + m a) / kp; the orientation servo works
    on the body-frame error with body-frame damping, so the same is applied to body angular velocity.
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation as R
    dt = np.gradient(t)
    Ps = gaussian_filter1d(P, sigma, axis=0, mode="nearest")
    v = np.gradient(Ps, t, axis=0)
    a = np.gradient(gaussian_filter1d(v, sigma, axis=0, mode="nearest"), t, axis=0)
    Pc = P + (servo["kd_translation"] * v + mass * a) / servo["kp_translation"]
    rot = R.from_quat(Q, scalar_first=True)
    rel = (rot[:-1].inv() * rot[1:]).as_rotvec() / np.diff(t)[:, None]
    w = np.zeros_like(P)
    w[1:-1] = 0.5 * (rel[:-1] + rel[1:])
    w[0], w[-1] = rel[0], rel[-1]
    w = gaussian_filter1d(w, sigma, axis=0, mode="nearest")
    al = np.gradient(gaussian_filter1d(w, sigma, axis=0, mode="nearest"), t, axis=0)
    corr = (servo["kd_rotation"] * w + inertia * al) / servo["kp_rotation"]
    Qc = (rot * R.from_rotvec(corr)).as_quat(scalar_first=True)
    return Pc, Qc


def wrist_mass(model, semantics, side):
    servo = semantics["pose_servos"][semantics["hands"][side]["arm"]["joints"][0]]
    m = float(model.body_subtreemass[model.body(servo["body"]).id])
    inertia = servo["kd_rotation"] ** 2 / (4 * servo["kp_rotation"])  # critically damped design
    return servo, m, inertia


def build_plan(task):
    demo = task.demo
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    plan = {"time_s": np.asarray(demo.time_s, float)}
    for s in ("left", "right"):
        h = demo.hands[s]
        P, Q, F, K, tg = retarget_hand(model, task.robot.semantics, s, h.joints_m, h.mano_quat[:, 0])
        plan[f"{s}_P"], plan[f"{s}_Q"], plan[f"{s}_F"] = P, Q, F
    return finalize(plan, model, task.robot.semantics)


def finalize(plan, model, semantics):
    for s in ("left", "right"):
        servo, m, inertia = wrist_mass(model, semantics, s)
        plan[f"{s}_Pc"], plan[f"{s}_Qc"] = servo_feedforward(plan["time_s"], plan[f"{s}_P"], plan[f"{s}_Q"],
                                                             servo, m, inertia)
    return plan
