"""Fit a supported left-hand pinch to the initial MANO observation."""
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
POINTS = [3, 5, 7, 8, 10, 12, 13, 14, 16, 18, 19, 20, 22, 24, 25, 26, 28, 31, 32, 33, 35]
REST = [0.55, 0.15, 1.1, 1., 0., 0., 0.]


def reference(task):
    p, q = task.demo.part_pose("cuboid")
    return p, R.from_quat(q, scalar_first=True), task.demo.hands["left"].joints_m[:, MANO]


PADS = [(13, 15), (23, 25), (33, 35), (43, 45), (55, 57)]


def initial_grasp(task, seed=8):
    model = mj.MjModel.from_xml_path(str(task.scene_xml))
    d = mj.MjData(model)
    p, r, hand = reference(task)
    d.qpos[36:43] = REST
    d.qpos[:3] = p[0]
    d.qpos[3:7] = r[0].as_quat(scalar_first=True)
    goal = (hand[0] - p[0]) * 1000
    weights = np.ones((21, 1))
    weights[4::4] = 2
    geoms = np.where(model.geom_contype[:58])[0][3:]
    pad_indices = [np.flatnonzero(np.isin(geoms, pad)) for pad in PADS]
    base = r[0] * R.from_euler("z", -90, degrees=True)
    target = base.apply([[0, 0, 36], [-17, 33, -7], [3, 34, -5], [15, 0, -35], [35, -10, -10]])
    fingers = [1.3, 0., .8, 0, 1.] + [.7, 0, 1., .6] * 3 + [.1, .8, 0, 1., .55]
    lo, hi = model.actuator_ctrlrange[:22].T
    angles = np.clip(fingers + np.random.default_rng(seed).normal(0, .28, 22), lo, hi)
    x0 = np.r_[-17.7, -109.4, 19.1, -2.21, -.727, -.242, angles]

    def residual(x):
        d.qpos[7:10] = p[0] + x[:3] / 1000
        d.qpos[10:14] = R.from_rotvec(x[3:6]).as_quat(scalar_first=True)
        d.qpos[14:36] = x[6:]
        mj.mj_fwdPosition(model, d)
        pts = (d.xpos[POINTS] - p[0]) * 1000
        dist = np.array([mj.mj_geomDistance(model, d, 3, g, .04, None) * 1000 for g in geoms])
        hit = np.array([dist[idx].min() for idx in pad_indices])
        coll = np.zeros(36)
        for c in d.contact:
            a, b = c.geom
            if a != 3:
                body = model.geom_bodyid[b]
                coll[body] = min(coll[body], c.dist * 1000)
        return np.concatenate([((pts - goal) * weights).ravel(), (x[6:] - x0[6:]) * 10,
                               ((pts[4::4] - target) * 4).ravel(), (hit + .65) * contact,
                               np.minimum(dist + .75, 0) * 33, coll * 23])

    for contact, steps in [(0., 20), (23., 30)]:
        fit = least_squares(residual, x0, bounds=(np.r_[[-np.inf]*6, lo], np.r_[[np.inf]*6, hi]),
                            max_nfev=steps, x_scale="jac", diff_step=1e-5)
        x0 = fit.x
    residual(x0)
    return d.qpos[7:36].copy()


def preload(model, d, p, strength):
    torque = np.zeros(model.nv)
    for pad in PADS:
        lines = np.zeros((2, 6))
        distances = [mj.mj_geomDistance(model, d, 3, g, .06, line) for g, line in zip(pad, lines)]
        i = np.argmin(distances)
        a, b = lines[i].reshape(2, 3)
        force = p - a
        mj.mj_applyFT(model, d, force * strength / np.linalg.norm(force), np.zeros(3),
                      b, model.geom_bodyid[pad[i]], torque)
    return d.qpos[14:36] + torque[12:34] / model.actuator_gainprm[:22, 0]
