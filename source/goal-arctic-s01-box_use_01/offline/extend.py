import phases as p
from phases import *

setup(108, [108, 117, 128, 142, 155], None, None)


def advance(start, end, mu, sd, name, it=18):
    for c, case in enumerate(cases):
        run(p.base_q, p.base_a, p.t0, start, *case, initial=p.state[c])
        p.state[c] = sim.latest
    p.t0 = start
    p.knots = end
    optimize(np.array(mu), sd, name, it)
    phase(p.base_a, rot, p.knots, np.load(name + ".npy").reshape(-1, 8))
    p.base_a[:, :, 7:] = np.clip(p.base_a[:, :, 7:], *m.actuator_ctrlrange[:22].T)


phase(p.base_a, rot, p.knots, np.load("early.npy").reshape(-1, 8))
p.base_a[:, :, 7:] = np.clip(p.base_a[:, :, 7:], *m.actuator_ctrlrange[:22].T)
sd = [5, 6, 6, 0.3, 6, 7, 6, 0.36]
advance(
    156,
    [156, 165, 175, 185, 195, 205, 218],
    [
        [7, 4, 7, 0.25, 9, 1, 6, 0.25],
        [8, 6, 6, 0.3, 10, 2, 6, 0.3],
        [6, 7, 6, 0.2, 8, 3, 4, 0.2],
        [6, 6, 6, 0.2, 9, 3, 5, 0.2],
        [6, 5, 5, 0.2, 9, 2, 5, 0.3],
        [6, 4, 5, 0.2, 9, 2, 4, 0.2],
        [2, 3, 2, 0.1, 3, 2, 1, 0.1],
    ],
    sd,
    "open",
    24,
)
