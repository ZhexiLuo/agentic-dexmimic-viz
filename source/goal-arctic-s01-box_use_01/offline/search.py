from sim import *
from grasp import carry
from multiprocessing import get_context


def test(args):
    params, lag, gain, damping, start, end = args
    q = raw.copy()
    a1 = act.copy()
    carry(q, a1, rot, 51, 116, params)
    a1[:, :, 7:] = np.clip(a1[:, :, 7:], *m.actuator_ctrlrange[:22].T)
    out, _ = run(q, a1, start, end, lag, gain, damping)
    out[:start, :] = np.c_[
        x[:start], u[:start], np.zeros(start), q[:start].reshape(start, -1)
    ]
    e = measure(out)[55:]
    err = np.linalg.norm(e[:, :3], axis=1) + 2 * e[:, 3]
    hand = np.concatenate([e[:, 5:7] - 10, e[:, 7:]], axis=1).max(1)
    loss = (
        0.4 * err.mean()
        + 0.6 * err.max()
        + np.maximum(hand - 24, 0).mean() * 2
        + np.maximum(hand - 28, 0).max() * 4
    )
    return np.array([loss, err.max(), hand.max(), e[:, 3].max(), err.mean()])


if __name__ == "__main__":
    rng = np.random.default_rng(23)
    mu = np.array([9, 6, 0, -0.3, 0.1, 0.22, 0.2, 0, 1, 0])
    std = np.array([6, 4, 3, 0.65, 0.12, 0.3, 0.27, 3, 3, 3])
    with get_context("fork").Pool(12) as pool:
        for i in range(10):
            z = np.r_[mu[None], rng.normal(mu, std, (35, len(mu)))]
            results = np.array(
                pool.map(
                    test,
                    [
                        (p, lag, g, dm, 36, 116)
                        for p in z
                        for lag, g, dm in [
                            (5, 1.0, 1.0),
                            (1, 1.035, 1.05),
                            (9, 0.965, 0.95),
                        ]
                    ],
                )
            )
            results = results.reshape(len(z), -1, 5)
            idx = np.argsort(results[:, :, 0].mean(1) + results[:, :, 0].max(1) * 0.6)
            top = z[idx[:7]]
            mu = top.mean(0)
            std = std * 0.32 + top.std(0) * 0.75
            print(i, top[0].round(3), results[idx[0]].round(1), flush=True)
            np.savez("search%d.npz" % i, z=z, results=results, idx=idx)
