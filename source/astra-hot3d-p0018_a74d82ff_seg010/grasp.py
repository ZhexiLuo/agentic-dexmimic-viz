import mujoco as mj
import numpy as np
from kinematics import TIPS

# Contact heights along the handle in millimetres, starting with the thumb.
GRIPS = [
    (25, [174, 201, 178, 156, 134]),
    (66, [93, 66, 88, 110, 132]),
    (90, [223, 191, 214, 237, 260]),
    (120, [144, 174, 152, 130, 108]),
]


def sites(index, angle, dy):
    y = np.array(GRIPS[index][1]) + dy
    n = np.array([np.cos(angle), np.sin(angle)])
    if index == 0:
        n = n[::-1]
    elif index == 3:
        n = -n
    normal = np.array([n[0], 0.0, n[1]])
    normal /= np.linalg.norm(normal)
    directions = np.tile(normal, (5, 1))
    directions[0] *= -1
    centers = np.stack([np.full(5, -14.0), y, np.full(5, -2.0)], axis=1)
    if index == 1:
        centers[0, 0] = -15.0
    return centers * 0.001, directions


def fit(hand, target, index, centers, directions, offset, thumb, radius, depth):
    q = hand.ik(target, steps=30)
    tangent = np.cross([0.0, 1.0, 0.0], directions[1])
    tangent *= [1, -1, 1, 1][index]
    desired = (
        centers
        + 0.001 * radius * directions
        + tangent * 0.001 * np.array([thumb] + [offset] * 4)[:, None]
    )
    m, d = hand.m, hand.d
    # Solve in object coordinates with the support plane out of reach.
    d.qpos[:3] = [0.0, 0.0, 1.0]
    d.qpos[7:10] = [2, 0, 1]
    d.qpos[36:39] = [2, 0, 1]
    goal = target + [0, 0, 1.0]
    desired[:, 2] += 1
    q[2] += 1
    weights = np.ones((21, 1))
    weights[TIPS] = 1.6
    for step in range(55):
        x = hand.fk(q)
        j = np.stack([hand.derivative(b, p) for b, p in zip(hand.ids, x)])
        a = [(weights[:, :, None] * j).reshape(-1, 28)]
        b = [(weights * (goal - x)).ravel()]
        pads = (1 - depth) * x[TIPS] + depth * x[TIPS - 1]
        pj = (1 - depth) * j[TIPS] + depth * j[TIPS - 1]
        w = 6
        a.append(w * pj.reshape(-1, 28))
        b.append(w * (desired - pads).ravel())
        if step >= 10:
            mj.mj_fwdPosition(m, d)
            for c in d.contact:
                i, other = c.geom
                if i <= 1 or c.dist >= -0.00015:
                    continue
                ji, jl = [hand.derivative(m.geom_bodyid[g], c.pos) for g in [i, other]]
                weight = 12 if i <= 26 else 5
                a.append((weight * c.frame[:3] @ (jl - ji))[None])
                b.append(np.array([weight * (-0.00015 - c.dist)]))
        delta = solve(np.vstack(a), np.concatenate(b), q[7:], hand)
        q = hand.advance(q, delta * (0.52 if step < 40 else 0.16))
    q[2] -= 1
    return q


def solve(a, b, f, hand):
    h = a.T @ a + np.diag([0.02] * 3 + [0.002] * 3 + [0.00055] * 22)
    r = a.T @ b
    delta = np.linalg.solve(h, r)
    fixed = np.zeros(28, dtype=bool)
    for _ in range(8):
        bad = (f + delta[6:] < hand.lo) | (f + delta[6:] > hand.hi)
        if not np.any(bad & ~fixed[6:]):
            break
        fixed[6:] |= bad
        delta[6:] = np.clip(f + delta[6:], hand.lo, hand.hi) - f
        free = ~fixed
        delta[free] = np.linalg.solve(
            h[free][:, free], r[free] - h[free][:, fixed] @ delta[fixed]
        )
    return delta


def squeeze(hand, q, directions, newtons):
    x = hand.fk(q)
    pads = 0.68 * x[TIPS] + 0.32 * x[TIPS - 1]
    jac = np.stack([hand.derivative(i, p)[:, 6:] for i, p in zip(hand.ids[TIPS], pads)])
    proportions = np.array([1, 0.25, 0.25, 0.25, 0.25])
    torque = np.einsum("ijk,ij,i->k", jac, -directions, newtons * proportions)
    gains = hand.m.actuator_gainprm[:22, 0]
    return np.clip(q[7:] + torque / gains, hand.lo, hand.hi) - q[7:]


def configuration(index, params, hand, local):
    angle, off, thumb, rad, depth, load, ratio, dy = params
    frame = GRIPS[index][0]
    centers, directions = sites(index, angle, dy)
    g = fit(hand, local[frame], index, centers, directions, off, thumb, rad, depth)
    u = squeeze(hand, g, directions, load)
    u[:5] *= ratio
    opening = squeeze(hand, g, directions, 10)
    return g, u, opening
