import mujoco as mj
import numpy as np
from kinematics import TIPS, Hand


def separation(h: Hand):
    rows = []
    for c in h.d.contact:
        a, b = h.m.geom_bodyid[c.geom]
        if min(a, b) >= h.bodies[0] and c.dist < 0:
            j = h.jac(b, c.pos) - h.jac(a, c.pos)
            rows.append((5 * c.frame[:3] @ j, -5 * c.dist))
    return rows


def grasp(h: Hand, local: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    depth, y, z = 0.0001, 0.001, 0.003
    m, d = h.m, h.d
    # Place a copy of the grasp geometry above the table for local-frame IK.
    center = np.array([0, 0, 1.5])
    d.qpos[7:14] = [0, 0, 1.5, 1, 0, 0, 0]
    target = local[100:760].mean(0) + center
    target[TIPS] = center + np.array(
        [
            [0.029, y - 0.004, z],
            [-0.028, y - 0.002, 0.021],
            [-0.028, y - 0.002, 0],
            [-0.028, y - 0.002, -0.022],
            [-0.049, 0.013, -0.04],
        ]
    )
    weights = np.ones(21)
    weights[TIPS] = [4, 4, 4, 4, 2]
    q = h.fit(target, weights=weights, constraints=separation)
    ends = [h.bodies[i - 1] for i in TIPS[:4]]
    surfaces = [np.where((m.geom_bodyid == b) & (m.geom_contype > 0))[0] for b in ends]
    fromto = np.empty(6)
    vertices = {}
    for g in np.where((m.geom_bodyid >= h.bodies[0]) & (m.geom_contype > 0))[0]:
        mesh = m.geom_dataid[g]
        start = m.mesh_vertadr[mesh]
        vertices[g] = m.mesh_vert[start : start + m.mesh_vertnum[mesh]].astype(float)

    side_geoms = [m.geom(f"o02_0055_00001_collision_{i}").id for i in (1, 2)]

    def constraints(h):
        rows = separation(h)
        for b, geoms, sign in zip(ends, surfaces, [1, -1, -1, -1]):
            best = 0.04
            for g in geoms:
                for obj in side_geoms:
                    dist = mj.mj_geomDistance(m, d, obj, g, best, fromto)
                    if dist < best:
                        best, point = dist, fromto[3:].copy()
            j = h.jac(b, point)
            rows.append((18 * sign * j[0], 18 * (-depth - best)))
            rows.append((3 * j[1], 3 * (y - point[1])))
        # At pickup the object's local +Y points up from the table.
        for g, verts in vertices.items():
            y_axis = d.geom_xmat[g].reshape(3, 3)[1]
            point = (
                d.geom_xpos[g]
                + d.geom_xmat[g].reshape(3, 3) @ verts[(verts @ y_axis).argmin()]
            )
            if point[1] < -0.008:
                rows.append(
                    (8 * h.jac(m.geom_bodyid[g], point)[1], 8 * (-0.008 - point[1]))
                )
        return rows

    q = h.fit(target, q, 60, weights, constraints)
    h.forward(q)
    # Map opposing normal forces through J transpose and finger servo stiffness.
    force = np.zeros(22)
    for b, f in zip(ends, [-3.0, 1.3, 1.0, 0.7]):
        point = d.xpos[b] + d.xmat[b].reshape(3, 3) @ [0.022, 0.007, 0]
        force += f * h.jac(b, point)[0, 6:]
    q[:3] -= center
    return q, force / m.actuator_gainprm[-22:, 0]
