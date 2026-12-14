import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

POINTS = [3, 5, 7, 8, 10, 12, 13, 14, 16, 18, 19, 20, 22, 24, 25, 26, 28, 31, 32, 33, 35]
MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]


BALANCE = np.array([1.0, -0.38, -0.31, -0.2, -0.11])


TARGET = [0.050, 0, 0.107, 0, -0.45]

DISTAL = np.array([13, 23, 33, 43, 55])


def grasp(model: mj.MjModel) -> tuple[mj.MjData, np.ndarray, np.ndarray]:
    a = mj.MjData(model)
    a.qpos[7:14] = [0, 0, 1, 1, 0, 0, 0]
    a.qpos[36:43] = [0.45, 0, 1, 1, 0, 0, 0]
    x0 = np.r_[
        [0.064, 0.003, 0.119, 0.01, -0.83],
        [1.52, -0.165, 0.675, 0.145, 0.62],
        [0.29, 0.04, 1.14, 0.66],
        [0.32, 0.03, 1.18, 0.67],
        [0.29, 0.03, 1.15, 0.66],
        [0.006, 0.225, 0.022, 1.19, 0.76],
    ]
    prior = x0.copy()
    prior[:5] = TARGET
    # Collision mesh 3 is the plate. Indices 5 through 57 cover the left hand.
    geoms = np.flatnonzero(model.geom_contype[5:58]) + 5
    weights = np.r_[[420, 180, 420, 12, 15], np.full(22, 1.3)]
    lo, hi = model.actuator_ctrlrange[:22].T
    tips = np.array([10, 16, 22, 28, 35])
    desired = np.array(
        [
            [0.011, -0.006, 0.008],
            [-0.011, -0.028, 0.004],
            [-0.011, -0.008, 0.006],
            [-0.011, 0.012, 0.007],
            [-0.011, 0.032, 0.004],
        ]
    )

    ends = np.zeros((58, 6))
    dist = np.full(58, 0.04)

    def closest():
        return DISTAL + 2 * (dist[DISTAL + 2] < dist[DISTAL])

    def residual(x: np.ndarray) -> np.ndarray:
        plane = R.from_rotvec([0, -x[4], x[3]])
        a.qpos[:3] = x[:3] + a.qpos[7:10]
        a.qpos[3:7] = (plane * R.from_euler("z", -90, degrees=True)).as_quat(scalar_first=True)
        a.qpos[14:36] = x[5:]
        mj.mj_fwdPosition(model, a)
        for i in geoms:
            dist[i] = mj.mj_geomDistance(model, a, 3, i, 0.04, ends[i])
        best = closest()
        contact = dist[best]
        # Penalize the lever arm between opposing contact forces.
        center = plane.inv().apply(BALANCE @ ends[best, :3])
        local = plane.inv().apply(a.xpos[tips] - a.qpos[:3])
        collision = np.zeros(58)
        for c in a.contact:
            if min(c.geom) > 3 and max(c.geom) < 58:
                collision[c.geom[0]] = min(collision[c.geom[0]], c.dist)
        return np.concatenate(
            (
                (x - prior) * weights,
                (local - desired).ravel() * 120,
                np.minimum(dist + 0.00012, 0) * 2800,
                (contact + 0.00012) * 2000,
                collision * 1800,
                center[1:] * 620,
            )
        )

    fit = least_squares(
        residual,
        x0,
        bounds=(np.r_[[-np.inf] * 5, lo], np.r_[[np.inf] * 5, hi]),
        max_nfev=65,
        diff_step=1e-4,
        ftol=1e-6,
    )
    residual(fit.x)
    best = closest()
    return a, best, ends[best, 3:]


def reference(task) -> tuple[np.ndarray, R, np.ndarray]:
    p, q = task.demo.part_pose("plate")
    return p, R.from_quat(q, scalar_first=True), task.demo.hands["left"].joints_m[:, MANO]


def settle(model: mj.MjModel) -> tuple[R, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data, best, contacts = grasp(model)
    lo, hi = model.actuator_ctrlrange[:22].T
    normal = data.xmat[1].reshape(3, 3)[:, 1]
    # Map a balanced normal squeeze into joint torques, then spring deflections.
    force = np.zeros(model.nv)
    for j, point, strength in zip(best, contacts, BALANCE):
        mj.mj_applyFT(
            model, data, -normal * strength * 4.5, np.zeros(3), point, model.geom_bodyid[j], force
        )
    preload = (
        force[12:34] + np.sign(force[12:34]) * model.dof_frictionloss[12:34] * 0.35
    ) / model.actuator_gainprm[:22, 0]
    command = np.clip(data.qpos[14:36] + preload, lo, hi)
    data.ctrl[:22] = command
    # Use the settled relative pose to initialize the physical trial.
    for _ in range(110):
        data.qfrc_applied[6:9] = 300 * (np.array([0, 0, 1]) - data.qpos[7:10]) - 62 * data.qvel[6:9]
        rot = R.from_quat(data.qpos[10:14], scalar_first=True)
        data.qfrc_applied[9:12] = -20 * rot.as_rotvec() - 4 * data.qvel[9:12]
        mj.mj_step(model, data)
    mj.mj_forward(model, data)
    obj = R.from_matrix(data.xmat[1].reshape(3, 3))
    wrist = R.from_matrix(data.xmat[2].reshape(3, 3))
    rel = wrist.inv() * obj
    offset = wrist.inv().apply(data.xpos[1] - data.xpos[2])
    points = obj.inv().apply(data.xpos[POINTS] - data.xpos[1])
    return rel, offset, points, np.clip(data.qpos[14:36], lo, hi), command
