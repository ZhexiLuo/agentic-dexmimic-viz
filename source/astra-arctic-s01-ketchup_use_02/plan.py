import argparse
from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
BODIES = np.array([4, 6, 8, 9, 11, 13, 14, 15, 17, 19, 20, 21, 23, 25, 26, 27, 29, 32, 33, 34, 36])
ROOT = Path(__file__).resolve().parent


def rot(q):
    return R.from_quat(q, scalar_first=True)


def quat(r):
    return r.as_quat(scalar_first=True)


def bounded(H, rhs, x, lo, hi) -> np.ndarray:
    # Freeze saturated finger joints and solve again for the free coordinates.
    step = np.linalg.solve(H, rhs)
    mask = np.zeros(28, bool)
    for _ in range(6):
        fixed = (x + step[6:]).clip(lo, hi) - x
        new = abs(fixed - step[6:]) > 1e-8
        if not new.any():
            break
        mask[6:] |= new
        step[6:] = fixed
        free = ~mask
        step[free] = np.linalg.solve(H[free][:, free], (rhs - H[:, mask] @ step[mask])[free])
    return step


def fit_hand(m: mj.MjModel, side: int, points: np.ndarray) -> np.ndarray:
    d = mj.MjData(m)
    ids = BODIES + side * 34
    start = 8 + 29 * side
    hand = d.qpos[start : start + 29]
    dof = 7 + side * 28
    lo, hi = m.actuator_ctrlrange[22 * side : 22 * side + 22].T
    hand[7:] = [0.8, 0.0, 0.3, 0, 0.2] + [0.35, 0, 0.45, 0.35] * 3 + [0.08, 0.35, 0, 0.45, 0.35]
    nominal = hand[7:].copy()
    mj.mj_kinematics(m, d)
    palm = [0, 5, 9, 13, 17]
    src = d.xpos[ids[palm]] - hand[:3]
    dst = points[0, palm] - points[0, 0]
    hand[:3] = points[0, 0]
    hand[3:7] = quat(R.align_vectors(dst, src)[0])
    jac = np.empty((21, 3, m.nv))
    vel = np.zeros(m.nv)
    weights = np.repeat([0.7] + [1, 1, 1, 5.0] * 5, 3)
    out = []
    for k, target in enumerate(points):
        prev = hand[7:].copy()
        for _ in range(25 if k == 0 else 6):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            for b, j in zip(ids, jac):
                mj.mj_jacBody(m, d, j, None, b)
            J = jac.reshape(63, -1)[:, dof : dof + 28]
            lhs = J.T * weights
            H = lhs @ J + np.diag([1e-5] * 3 + [0.00035] * 3 + [0.00042] * 22)
            rhs = lhs @ (target - d.xpos[ids]).ravel()
            rhs[6:] += 0.00025 * (prev - hand[7:]) + 0.000022 * (nominal - hand[7:])
            step = bounded(H, rhs, hand[7:], lo, hi)
            vel[dof : dof + 28] = np.clip(step, -0.28, 0.28)
            mj.mj_integratePos(m, d.qpos, vel, 1.0)
            hand[7:] = hand[7:].clip(lo, hi)
        out.append(hand.copy())
    return np.array(out)


def smooth(q, sigma=0.84):
    q = gaussian_filter1d(q, sigma, axis=0, mode="nearest")
    q = CubicSpline(np.arange(len(q)), q)(np.arange(10 * (len(q) - 1) + 1) / 10)
    q[:, :, 3:7] /= np.linalg.norm(q[:, :, 3:7], axis=-1, keepdims=True)
    return q


def targets(m: mj.MjModel, q: np.ndarray) -> np.ndarray:
    u = q.copy()
    for side in range(2):
        p = q[:, side, :3]
        r = rot(q[:, side, 3:7])
        f = q[:, side, 7:]
        v = np.gradient(p, axis=0) * 300
        w = (r[1:] * r[:-1].inv()).as_rotvec() * 300
        w = np.vstack((w, w[-1]))
        u[:, side, :3] += (62.4 * v + 3.25 * np.gradient(v, axis=0) * 300) / 300
        delta = (4.07 * w + 0.207 * np.gradient(w, axis=0) * 300) / 20
        delta /= np.maximum(1, np.linalg.norm(delta, axis=1, keepdims=True) / 2.98)
        u[:, side, 3:7] = quat(R.from_rotvec(delta) * r)
        vf = np.gradient(f, axis=0) * 300
        u[:, side, 7:] += vf * 0.044
    return u


def build(task) -> None:
    m = mj.MjModel.from_xml_path(str(task.scene_xml))
    hands = [task.demo.hands[s].joints_m[:, MANO] for s in task.hand_sides]
    raw = np.stack([fit_hand(m, i, h) for i, h in enumerate(hands)], axis=1)
    q = smooth(raw)
    from handover import adjust, prepare

    work, base = prepare(m, task.demo, q)
    q = adjust(base, np.load(ROOT / "handover.npy"), work[3])
    from hold import support

    q = support(q, work)
    np.savez(ROOT / "plan.npz", q=q, u=targets(m, q))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task")
    build(h2r_io.load_task(parser.parse_args().task))
