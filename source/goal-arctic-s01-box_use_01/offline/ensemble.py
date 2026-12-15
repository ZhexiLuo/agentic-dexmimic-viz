from world import *

q, ac = raw.copy(), act.copy()
for left, right in [(51, 118), (236, 261), (350, 384), (483, 615), (750, 819)]:
    carry(q, ac, rot, left, right, p0)
for key, frames in [
    ("early", [108, 117, 128, 142, 155]),
    ("open", [156, 165, 175, 185, 195, 205, 218]),
]:
    phase(ac, rot, frames, np.load(key + ".npy").reshape(-1, 8))
ac[:, :, 7:] = np.clip(ac[:, :, 7:], *m.actuator_ctrlrange[:22].T)


def apply(actions, times, coeff):
    a1 = actions.copy()
    phase(a1, rot, times, coeff)
    a1[:, :, 7:] = np.clip(a1[:, :, 7:], *m.actuator_ctrlrange[:22].T)
    return a1


def test_run(args):
    c, cmd = args
    a1 = apply(ac, knots, cmd)
    z, _ = rollout(q, a1, c, start, end, state[c])
    e = errors(z, start, end)
    b = e.max(1)
    err = np.minimum(5, b)
    score = (
        err.mean()
        + 0.25 * err.max()
        + 3 * np.maximum(err - 0.78, 0).mean()
        + 0.4 * e[:, 0].clip(0, 3).mean()
        + 0.6 * err[-5:].mean()
    )
    return score, err.max(), e[-1, 0], start + err.argmax()


def initial(c):
    return rollout(q, ac, c, 0, start)[1]


def improve(s, stop, count, scale):
    global ac, start, end, knots, state
    start, end = s, stop
    knots = np.linspace(s, stop - 1, 1 + round((stop - s) / 9)).round().astype(int)
    mu = np.zeros((len(knots), 8))
    std = np.tile([5, 6, 5, 0.28, 6, 6, 5, 0.28], (len(knots), 1)) * scale
    floor = std * 0.18
    best = 1e3
    rng = np.random.default_rng(s)
    with get_context("fork").Pool(5) as pool:
        state = pool.map(initial, range(5))
    with get_context("fork").Pool(20) as pool:
        for i in range(count):
            cand = rng.normal(mu, std, (28, *mu.shape))
            cand[0] = mu
            if i:
                cand[1] = chosen
            val = np.array(
                pool.map(
                    test_run, [(c, a) for a in cand for c in range(5)], chunksize=1
                )
            ).reshape(len(cand), 5, -1)
            obj = val[:, :, 0].mean(1) + val[:, :, 0].max(1) * 0.7
            idx = np.argsort(obj)
            elite = cand[idx[:6]]
            mu = elite.mean(0)
            std = np.maximum(std * 0.32 + elite.std(0) * 0.73, floor)
            k = idx[0]
            if obj[k] < best:
                best = obj[k]
                chosen = cand[k].copy()
                print(
                    start,
                    i,
                    round(best, 3),
                    val[k, :, 1].round(2),
                    val[k, :, 2].round(2),
                    flush=True,
                )
                np.savez(f"profile_{s}.npz", knots=knots, coeff=chosen)
            if i >= 4 and val[k, :, 1].max() < 0.78 and val[k, :, 2].max() < 0.44:
                break
    ac = apply(ac, knots, chosen)


if __name__ == "__main__":
    for window in [
        (108, 154, 11, 0.9),
        (154, 192, 14, 1.0),
        (192, 233, 12, 0.85),
        (233, 270, 10, 0.9),
        (270, 342, 10, 0.9),
        (342, 389, 12, 0.9),
        (389, 429, 10, 0.8),
        (429, 472, 12, 1.0),
        (472, 506, 12, 1.0),
    ]:
        improve(*window)
