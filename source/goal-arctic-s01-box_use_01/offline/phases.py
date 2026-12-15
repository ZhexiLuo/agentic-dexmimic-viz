from search import *
import sim
from grasp import phase
from pathlib import Path

theta = d.arrays["joint_hinge_rad"].ravel()
p0 = [11, 7, 4, 0.1, 0, 0.06, 0.12, 0, 5, -2]
grid = np.load(Path(__file__).resolve().parents[1] / "results/spec/surface_points.npz")[
    "points"
][:, ::4]


def errors(z, start, end):
    mat = R.from_quat(z[start:end, 3:7], scalar_first=True)
    orient = (mat.inv() * r[start:end]).magnitude()
    hinge = z[start:end, 7]
    top = mat * R.from_euler("z", -hinge[:, None])
    truth = r[start:end] * R.from_euler("z", -theta[start:end, None])
    dx = z[start:end, :3] - x[start:end]
    dist = []
    for RR, RT, v in [(mat, r[start:end], grid[0]), (top, truth, grid[1])]:
        dist.append(
            np.linalg.norm(
                v @ (RR.as_matrix() - RT.as_matrix()).transpose(0, 2, 1) + dx[:, None],
                axis=2,
            ).mean(1)
            * 1000
        )
    hand = []
    for i in range(start, end):
        a.qpos[:] = z[i]
        mj.mj_kinematics(m, a)
        e = np.linalg.norm(a.xpos[ids] - h[i], axis=2) * 1000
        hand.append([*e.mean(1), *e[:, 4::4].mean(1)])
    return np.c_[
        np.mean(dist, 0),
        orient * 57.3,
        (top.inv() * truth).magnitude() * 57.3,
        np.abs(hinge - theta[start:end]) * 57.3,
        hand,
    ] / [50, 30, 30, 30, 40, 40, 30, 30]


cases = [(5, 1.0, 1.0), (1, 1.035, 1.05), (9, 0.965, 0.95)]


def setup(start, times, mu, sd):
    global state, t0, knots, base_q, base_a
    t0 = start
    knots = times
    base_q = raw.copy()
    base_a = act.copy()
    carry(base_q, base_a, rot, 51, 118, p0)
    base_a[:, :, 7:] = np.clip(base_a[:, :, 7:], *m.actuator_ctrlrange[:22].T)
    state = []
    for lag, g, dm in cases:
        run(base_q, base_a, 36, t0, lag, g, dm)
        state.append(sim.latest)


def evaluate(args):
    par, c = args
    a1 = base_a.copy()
    phase(a1, rot, knots, par.reshape(-1, 8))
    a1[:, :, 7:] = np.clip(a1[:, :, 7:], *m.actuator_ctrlrange[:22].T)
    out, _ = run(base_q, a1, t0, knots[-1], *cases[c], initial=state[c])
    ratios = errors(out, t0, knots[-1])
    bad = ratios.max(1)
    score = (
        np.minimum(bad, 5).mean()
        + np.minimum(bad, 5).max() * 0.25
        + np.minimum(np.maximum(bad - 0.85, 0), 3).mean() * 3
    )
    return np.r_[score, ratios.max(0), bad.argmax() + t0]


def optimize(mu, sd, name, count):
    rng = np.random.default_rng(7)
    mu = mu.ravel()
    std = np.tile(sd, len(mu) // 8)
    floor = std * 0.14
    best = 1e3
    with get_context("fork").Pool(16) as pool:
        for i in range(count):
            z = np.r_[mu[None], rng.normal(mu, std, (47, len(mu)))]
            initial = np.array(pool.map(evaluate, [(p, 0) for p in z]))
            cand = np.argsort(initial[:, 0])[:16]
            other = np.array(
                pool.map(evaluate, [(z[j], s) for j in cand for s in (1, 2)])
            ).reshape(16, 2, -1)
            vals = np.concatenate((initial[cand, None], other), 1)
            score = vals[:, :, 0].mean(1) + vals[:, :, 0].max(1) * 0.5
            order = np.argsort(score)
            top = z[cand[order[:8]]]
            mu = top.mean(0)
            std = np.maximum(floor, std * 0.3 + top.std(0) * 0.72)
            k = order[0]
            print(i, round(score[k], 3), vals[k].max(0).round(2))
            if score[k] < best:
                best = score[k]
                np.save(name, top[0])


if __name__ == "__main__":
    mu = np.array(
        [
            [4, 4, 2, 0.1, 4, 4, 2, 0.1],
            [8, 4, 5, 0.25, 9, 2, 4, 0.3],
            [7, 5, 5, 0.15, 9, 4, 6, 0.25],
            [7, 5, 6, 0.25, 10, 3, 3, 0.3],
            [6, 5, 6, 0.25, 9, 3, 3, 0.3],
        ]
    )
    sd = [5, 5, 5, 0.32, 6, 6, 6, 0.36]
    setup(108, [108, 117, 128, 142, 155], mu, sd)
    optimize(mu, sd, "early", 15)
