from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

SIDES = ("left", "right")
ORDER = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]


def reference(task) -> np.ndarray:
    return np.stack(
        [task.demo.hands[s].joints_m[:, ORDER] for s in SIDES], axis=1
    ).astype(float)


def points(m: mj.MjModel) -> np.ndarray:
    names = ["hand_C_MC", "thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"]
    names.extend(
        f"{f}_{b}"
        for f in ("index", "middle", "ring", "pinky")
        for b in ("PP", "MP", "DP", "fingertip")
    )
    return np.array([[m.body(f"{s}_{n}").id for n in names] for s in SIDES])


def solve(task, m: mj.MjModel, hands: np.ndarray) -> np.ndarray:
    d = mj.MjData(m)
    ids = points(m)
    q = d.qpos[8:].reshape(2, 29)
    q[:, 7:] = (
        [0.65, 0, 0.32, 0, 0.3] + [0.2, 0, 0.4, 0.25] * 3 + [0, 0.2, 0, 0.4, 0.25]
    )
    mj.mj_kinematics(m, d)
    for j in range(2):
        src = d.xpos[ids[j]] - q[j, :3]
        target = hands[0, j]
        rot, _ = R.align_vectors(target - target.mean(0), src - src.mean(0))
        q[j, :3] = target.mean(0) - rot.apply(src.mean(0))
        q[j, 3:7] = rot.as_quat(scalar_first=True)
    weights = np.ones(21)
    weights[4::4] = 3
    w = np.repeat(weights, 3)
    jac = np.empty((2, 21, 3, m.nv))
    reg = np.diag([0.08**2] * 3 + [0.023**2] * 3 + [0.016**2] * 22)
    out = []
    for frame, target in enumerate(hands):
        prev = q.copy()
        for _ in range(24 if frame == 0 else 4):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            residual = (target - d.xpos[ids]).reshape(2, 63)
            for j, start in enumerate((7, 35)):
                for a, b in zip(jac[j], ids[j]):
                    mj.mj_jacBody(m, d, a, None, b)
                J = jac[j].reshape(63, -1)[:, start : start + 28] * w[:, None]
                g = J.T @ (w * residual[j])
                g[6:] += 0.00018 * (prev[j, 7:] - q[j, 7:]) - 0.000023 * q[j, 7:]
                H = J.T @ J + reg
                delta = np.linalg.solve(H, g)
                low, high = m.actuator_ctrlrange[:22].T - q[j, 7:]
                fixed = np.zeros(28, bool)
                for k in range(5):
                    new = (
                        np.flatnonzero(
                            ((delta[6:] < low) | (delta[6:] > high)) & ~fixed[6:]
                        )
                        + 6
                    )
                    if not len(new):
                        break
                    fixed[new] = True
                    delta[6:] = np.clip(delta[6:], low, high)
                    delta[~fixed] = np.linalg.solve(
                        H[~fixed][:, ~fixed],
                        g[~fixed] - H[~fixed][:, fixed] @ delta[fixed],
                    )
                q[j, :3] += delta[:3]
                mj.mju_quatIntegrate(q[j, 3:7], delta[3:6], 1.0)
                q[j, 7:] = np.clip(q[j, 7:] + delta[6:], *m.actuator_ctrlrange[:22].T)
        out.append(q.copy())
    return np.array(out)


def smooth(q: np.ndarray, width: float) -> np.ndarray:
    x = gaussian_filter1d(q, width, axis=0, mode="nearest")
    x[:, :, 3:7] /= np.linalg.norm(x[:, :, 3:7], axis=2, keepdims=True)
    return x


def commands(m: mj.MjModel, q: np.ndarray) -> np.ndarray:
    d = mj.MjData(m)
    v = np.zeros((len(q), m.nv))
    for i in range(1, len(q)):
        mj.mj_differentiatePos(
            m,
            v[i],
            1 / 30,
            np.r_[d.qpos[:8], q[i - 1].ravel()],
            np.r_[d.qpos[:8], q[i].ravel()],
        )
    v = (v + np.roll(v, -1, axis=0)) / 2
    acc = np.roll(v, -1, axis=0) - np.roll(v, 1, axis=0)
    acc *= 15
    a = q.copy()
    torque = np.zeros(m.nv)
    kp = m.actuator_gainprm[:, 0].reshape(2, -1)
    kd = -m.actuator_biasprm[:, 2].reshape(2, -1)
    for i, x in enumerate(a):
        d.qpos[8:] = q[i].ravel()
        d.qvel[:] = v[i]
        mj.mj_fwdPosition(m, d)
        mj.mj_fwdVelocity(m, d)
        d.qacc[:] = acc[i]
        mj.mj_rne(m, d, 1, torque)
        tau = (torque - d.qfrc_passive)[7:].reshape(2, 28)
        vel = v[i, 7:].reshape(2, 28)
        x[:, :3] += (tau[:, :3] + 62.42 * vel[:, :3]) / 300
        for j in range(2):
            mj.mju_quatIntegrate(
                x[j, 3:7], (tau[j, 3:6] + 4.07 * vel[j, 3:6]) / 20, 1.0
            )
        x[:, 7:] += (tau[:, 6:] + kd * vel[:, 6:]) / kp
        x[:, 7:] = np.clip(x[:, 7:], *m.actuator_ctrlrange[:22].T)
    return a


def build(path: Path) -> tuple[np.ndarray, np.ndarray]:
    task = h2r_io.load_task(path)
    m = mj.MjModel.from_xml_path(str(task.scene_xml))
    q = smooth(solve(task, m, reference(task)), 1.1)
    from grasp import adjust

    return adjust(task, m, q, commands(m, q))
