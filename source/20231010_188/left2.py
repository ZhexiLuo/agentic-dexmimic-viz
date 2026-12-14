"""Refine the left approach using two nominal tool and right hand paths."""

import argparse
from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

from left import BODIES, MANO


def contacts(model: mj.MjModel, data: mj.MjData, scenes: np.ndarray):
    for i, scene in enumerate(scenes):
        data.qpos[:14] = scene[:14]
        data.qpos[43:] = scene[43:]
        mj.mj_fwdPosition(model, data)
        for c in data.contact:
            a, b = model.geom_bodyid[c.geom]
            if not (3 <= a < 37 or 3 <= b < 37):
                continue
            other = b if 3 <= a < 37 else a
            if i and other != 1 and other < 37:
                continue
            kind = min(other, 3) if other < 37 else 4
            yield kind, c, a, b


def fit(model, data, hand, scenes, prev, frame):
    jac = np.empty((3, model.nv))
    delta = np.zeros(model.nv)
    bound = np.r_[[0.009] * 3, [0.11] * 25]
    regularizer = np.diag(np.r_[[0.25] * 3, [0.035] * 3, [0.015] * 22])
    for step in range(9):
        rows, residual = [], []
        for kind, c, a, b in contacts(model, data, scenes):
            gap = (0.004, 0.010, 0.009, 0.0008, 0.010)[kind]
            mj.mj_jac(model, data, jac, None, c.pos, b)
            row = c.frame[:3] @ jac[:, 12:40]
            mj.mj_jac(model, data, jac, None, c.pos, a)
            rows.append(row - c.frame[:3] @ jac[:, 12:40])
            residual.append(gap - c.dist)
        if 10 <= frame <= 33:
            y = np.interp(frame, [10, 12, 16, 21, 23, 28, 31, 33],
                          [-0.146, -0.15, -0.156, -0.165, -0.169, -0.178, -0.181, -0.178])
            for body in [14, 15, 17, 20, 21, 23, 26, 27, 29]:
                mj.mj_jacBody(model, data, jac, None, body)
                rows.append(-jac[1, 12:40].copy())
                residual.append(data.xpos[body, 1] - y)
        A, b = np.array(rows), np.array(residual)
        rows, residual = [], []
        for i, body in enumerate(BODIES):
            mj.mj_jacBody(model, data, jac, None, body)
            diff = hand[i] - data.xpos[body]
            weight = 2.3 if i and i % 4 == 0 else 1.
            weight /= np.sqrt(1 + np.linalg.norm(diff) / 0.009)
            rows.extend(weight * jac[:, 12:40])
            residual.extend(weight * diff)
        q = data.qpos[21:43]
        lo, hi = model.jnt_range[3:25].T - q
        mat = np.vstack([rows, regularizer, regularizer])
        target = np.r_[residual, regularizer @ np.r_[np.zeros(6), prev[7:] - q], np.zeros(28)]
        limits = np.maximum(-bound, np.r_[-bound[:6], lo]), np.minimum(bound, np.r_[bound[:6], hi])
        factor = np.r_[[0.1] * 3, np.ones(25)]
        H = (mat * factor).T @ (mat * factor)
        g = (mat * factor).T @ target
        C = A * factor
        constraints = dict(type="ineq", fun=lambda x: C @ x - b, jac=lambda x: C)
        result = minimize(lambda x: 1000 * (0.5 * x @ H @ x - g @ x), np.zeros(28),
                          jac=lambda x: 1000 * (H @ x - g), method="SLSQP",
                          bounds=list(zip(limits[0]/factor, limits[1]/factor)),
                          constraints=[constraints], options={"ftol": 1e-7, "maxiter": 24})
        delta[12:40] = result.x * factor
        mj.mj_integratePos(model, data.qpos, delta, 0.75)
    return data.qpos[14:43].copy()


def refine(model, data, paths, q):
    jac = np.empty((3, model.nv))
    factor = np.r_[[0.08] * 3, [0.5] * 3, np.ones(22)]
    for width in (10, 7, 4, 2):
        corrections = np.zeros((len(q), model.nv))
        for i in range(100, 370, 2):
            data.qpos[14:43] = q[i]
            rows, residual = [], []
            for kind, c, a, b in contacts(model, data, paths[i]):
                gap = (0.0035, 0.010, 0.009, 0.0006, 0.010)[kind]
                if c.dist > gap + 0.004:
                    continue
                mj.mj_jac(model, data, jac, None, c.pos, b)
                row = c.frame[:3] @ jac[:, 12:40]
                mj.mj_jac(model, data, jac, None, c.pos, a)
                rows.append(row - c.frame[:3] @ jac[:, 12:40])
                residual.append(gap - c.dist)
            if max(residual, default=0) > 0.00003:
                A = 100 * np.array(rows) * factor
                b = 100 * np.array(residual)
                lo, hi = model.jnt_range[3:25].T - q[i, 7:]
                constraints = dict(type="ineq", fun=lambda x: A @ x - b, jac=lambda x: A)
                result = minimize(lambda x: 0.5 * x @ x, np.zeros(28),
                                  jac=lambda x: x, method="SLSQP",
                                  bounds=[(-0.15, 0.15)] * 6 + list(zip(lo, hi)),
                                  constraints=[constraints], options={"ftol": 1e-8, "maxiter": 10})
                corrections[i, 12:40] = result.x * factor
        updates = gaussian_filter1d(corrections, width, axis=0)
        for i in range(90, 410):
            data.qpos[14:43] = q[i]
            mj.mj_integratePos(model, data.qpos, updates[i], 3.)
            q[i] = data.qpos[14:43]
            q[i, 7:] = q[i, 7:].clip(*model.jnt_range[3:25].T)


def plan(task: Path, root: Path):
    model = mj.MjModel.from_xml_path(str(task / "scene.xml"))
    data = mj.MjData(model)
    model.geom_margin[:52] = 0.015
    model.geom_margin[52:106] = 0.0018
    model.geom_margin[106:] = 0.012
    reference = h2r_io.load_task(task).demo.hands["left"].joints_m[:, MANO]
    paths = np.stack([np.load(root / name) for name in ("sim5.npy", "simk.npy")], axis=1)
    q = np.load(root / "left.npz")["q"]
    poses = q[::10].copy()
    data.qpos[14:43] = poses[9]
    for i in range(10, 42):
        poses[i] = fit(model, data, reference[i], paths[10 * i], poses[i - 1], i)
    data.qpos[14:43] = poses[24]
    for i in range(23, 9, -1):
        poses[i] = fit(model, data, reference[i], paths[10 * i], poses[i + 1], i)
    smooth = gaussian_filter1d(poses, 0.59, axis=0)
    frames = np.arange(90, 431) / 10
    new = CubicSpline(np.arange(len(smooth)), smooth)(frames)
    weight = np.interp(frames, [9, 13, 33, 42], [0, 1, 1, 0])
    weight = 0.5 - 0.5 * np.cos(np.pi * weight[:, None])
    q[90:431] += weight * (new - q[90:431])
    q[90:431, 3:7] /= np.linalg.norm(q[90:431, 3:7], axis=1, keepdims=True)
    q[90:431, 7:] = q[90:431, 7:].clip(*model.jnt_range[3:25].T)
    refine(model, data, paths, q)
    np.savez_compressed(root / "left2.npz", q=q)
    errors = []
    gaps = np.full((451, 5), 30.)
    for i in range(len(q)):
        data.qpos[14:43] = q[i]
        if i <= 450:
            for kind, c, a, b in contacts(model, data, paths[i]):
                gaps[i, kind] = min(gaps[i, kind], c.dist * 1000)
        if i % 10 == 0:
            mj.mj_kinematics(model, data)
            dist = np.linalg.norm(reference[i//10] - data.xpos[BODIES], axis=1) * 1000
            errors.append([dist.mean(), dist[4::4].mean()])
            if 100 <= i <= 420:
                print(i, np.round(errors[-1], 2), np.round(dist[4::4], 2), np.round(gaps[i], 2))
    print("Min gap", gaps.min(0), gaps.argmin(0))
    print("Max errors", np.max(errors, axis=0), np.argmax(errors, axis=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    args = parser.parse_args()
    plan(args.task, Path(__file__).resolve().parent)
