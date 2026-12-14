"""Optional offline search over grip forces, lift offsets and wrist pitch."""

import argparse
from multiprocessing import get_context
from pathlib import Path

import mujoco as mj
import numpy as np
from plan import Hand, approach_and_release, control, rot, scoop


def rollout(u, n, start=94):
    m = mj.MjModel.from_xml_path(str(path / "scene.xml"))
    d = mj.MjData(m)
    d.qpos[:7] = np.r_[a.p[0], a.r[0].as_quat(scalar_first=True)]
    d.qpos[43:46] = [0, 0, 3]
    d.qpos[7:10] = [1.5, 1.5, 1]
    d.qpos[14:43] = v[start]
    q = d.qpos[14:43]
    vel = d.qvel[12:40]
    obj = d.qpos[:7]
    hist = []
    w = np.zeros(3)
    ts = np.clip(np.arange(start * 10, n * 10) * 0.1, 0, len(u) - 1.000001)
    ii = ts.astype(int)
    cmds = u[ii] + (ts - ii)[:, None] * (u[ii + 1] - u[ii])
    cmds[:, 3:7] /= np.linalg.norm(cmds[:, 3:7], axis=1, keepdims=True)

    for tick, x in enumerate(cmds):
        if tick % 10 == 0:
            hist.append(np.r_[q, obj])
        d.ctrl[:22] = x[7:]
        d.qfrc_applied[12:15] = 300 * (x[:3] - q[:3]) - 62.43 * vel[:3]
        mj.mju_subQuat(w, x[3:7], q[3:7])
        d.qfrc_applied[15:18] = 20 * w - 4.07 * vel[3:6]
        mj.mj_step(m, d)
    return np.array(hist)


def score(par, n=205):
    h = rollout(control(a, v, par), n)
    idx = np.arange(94, n)
    d = np.linalg.norm(h[:, 29:32] - a.p[idx], axis=1) * 1000
    dr = (a.r[idx].inv() * rot(h[:, 32:])).magnitude() * 57
    dh = np.linalg.norm(np.array([a.fk(x) for x in h[:, :29]]) - a.h[idx], axis=2) * 1000
    tips = dh[:, 16:].mean(1)
    hand = dh.mean(1)

    loss = (
        d[-1]
        + 0.7 * dr[-1]
        + 0.3 * d.max()
        + 0.4 * dr.max()
        + d[40:75].mean()
        + sum(np.maximum(tips - 24, 0)) * 0.12
        + max(tips.max() - 25, 0) * 2
    )
    return np.array(
        [loss, d[-1], dr[-1], d.max(), dr.max(), tips.max(), hand.max(), idx[tips.argmax()], *par]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    path = parser.parse_args().task
    a = Hand(path, "left")
    v = scoop(a, approach_and_release(a))
    rng = np.random.default_rng(4)
    with get_context("fork").Pool(7) as pool:
        lo = np.array([2, 0, 0, -1, -11, -12, -6, -15, 1, 2, 0, -0.12])
        hi = np.array([13, 10, 3, 2, 2, 5, 10, 1, 6, 11, 7, 0.22])
        pop = rng.uniform(lo, hi, (63, len(lo)))
        top = np.empty((0, 20))
        for i in range(6):
            scores = np.stack(pool.map(score, pop))
            scores = np.vstack([top, scores])
            top = scores[np.argsort(scores[:, 0])[:12]]
            print(i, top[:3], flush=True)
            print(top[0, 8:].tolist())
            pop = np.clip(
                rng.normal(top[:, 8:].mean(0), top[:, 8:].std(0) + 0.025 * (hi - lo), size=pop.shape), lo, hi
            )
