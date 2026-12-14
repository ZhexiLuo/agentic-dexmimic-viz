import argparse
from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from plan import ORDER, TIPS, Hand, build, local, quat, rotation, to_world
from scipy.spatial.transform import Rotation as R


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def grasp(h, demo, path, part, j, targets, normal, force, debug=False):
    p, q = demo.part_pose(part)
    r = rotation(q[j]).inv()
    y = local(demo, part, demo.hands[h.side].joints_m[:, ORDER])[j]
    z = path[j].copy()
    z[:3] = r.apply(z[:3] - p[j])
    z[3:7] = quat(r * rotation(z[3:7]))
    goals = np.array(targets) * 0.001
    n = len(goals)
    tips = TIPS[:n]
    normal = unit(np.array(normal, dtype=float))
    axes = np.repeat(normal[None], n, axis=0)
    axes[1:] *= -1
    g = h.m.actuator_gainprm[:22, 0]
    pads = h.ids[3 : 4 * n : 4]

    def centers():
        mat = h.d.xmat[pads].reshape(-1, 3, 3)
        return h.d.xpos[pads] + mat[:, :, 0] * 0.019 - mat[:, :, 1] * 0.0015

    def jacobian():
        J = np.empty((n, 3, h.m.nv))
        for i, b in enumerate(pads):
            mj.mj_jac(h.m, h.d, J[i], None, centers()[i], b)
        return J[:, :, h.v]

    w = np.ones(21)
    w[TIPS] = 1.6
    w[tips] = 0.65
    prior = z.copy()
    for k in range(45):
        points = h.points(z)
        J = h.linearize()
        jp = jacobian()
        scale = min(25, 2 + k * 1.5)
        A = np.vstack(
            ((w[:, None, None] * J).reshape(-1, 28), scale * jp.reshape(-1, 28))
        )
        e = np.r_[
            (w[:, None] * (y - points)).ravel(), scale * (goals - centers()).ravel()
        ]
        H = A.T @ A + np.diag([0.1] * 3 + [0.0003] * 3 + [0.00034] * 22)
        b = A.T @ e
        b[6:] += 0.00008 * (prior[7:] - z[7:])
        for _ in range(10):
            dx = np.linalg.solve(H, b)
            clipped = (z[7:] + dx[6:]).clip(*h.bounds) - z[7:]
            active = np.flatnonzero(abs(dx[6:] - clipped) > 1e-7)
            if not len(active):
                break
            ids = active + 6
            b -= H[:, ids] @ clipped[active]
            H[ids, :] = H[:, ids] = 0
            H[ids, ids] = 1
            b[ids] = clipped[active]
        dx *= min(0.8, 0.2 / np.max(abs(dx)))
        z[:3] += dx[:3]
        mj.mju_quatIntegrate(z[3:7], dx[3:6], 1.0)
        z[7:] += dx[6:]
    h.points(z)
    h.linearize()
    jp = jacobian()[:, :, 6:]
    forces = axes.copy()
    forces[1:] /= n - 1
    torques = np.einsum("ij,ijk->k", forces, jp)

    def close(f):
        out = z.copy()
        out[7:] = (z[7:] + f * torques / g).clip(*h.bounds)
        return out

    return close


def segment(demo, path, part, close, keys, floor=0, shift=0):
    idx = np.arange(keys[0][0], keys[-1][0] + 1)
    poses = to_world(
        demo,
        part,
        np.stack(
            [close(v) for v in np.interp(np.arange(len(path)), *np.array(keys).T[:2])]
        ),
    )
    if floor:
        p, q = demo.part_pose(part)
        axis = rotation(q).apply([0.0, 0.0, 1.0])
        a = demo.arrays["joint_hinge_rad"].ravel()
        da = np.minimum(a - np.deg2rad(floor), 0) + np.deg2rad(shift)
        if idx[0] == 88:
            da += np.deg2rad(
                np.interp(np.arange(len(a)), [84, 89, 94, 99], [0, 6, 6, 0])
            )
        rot = R.from_rotvec(axis * da[:, None])
        poses[:, :3] = p + rot.apply(poses[:, :3] - p)
        poses[:, 3:7] = quat(rot * rotation(poses[:, 3:7]))
    src = path[idx]
    dst = poses[idx]
    w = np.interp(idx, *np.array(keys).T[[0, 2]])[:, None]
    r1, r2 = rotation(src[:, 3:7]), rotation(dst[:, 3:7])
    path[idx] = src + w * (dst - src)
    path[idx, 3:7] = quat(R.from_rotvec(w * (r2 * r1.inv()).as_rotvec()) * r1)


def modify(
    task,
    base,
    f=19,
    g=4,
    debug=False,
    dx=-6,
    dy=9,
    span=21,
    j=76,
    floor=23,
    shift=2,
    dxr=10,
    stop=119,
    deep=1,
    dt=4,
    dh=1,
    release=134,
):
    demo = task.demo
    m = mj.MjModel.from_xml_path(str(task.scene_xml))
    l, r = [Hand(m, s) for s in task.hand_sides]
    path = base.copy()
    left, right = path.transpose(1, 0, 2)
    grip = grasp(
        l,
        demo,
        left,
        "bottom",
        j,
        np.array(
            [
                [-59 + dt, 5 + dh, -52],
                [-59 + span, 5 - 0.15 * span, 19],
                [-59 - span, 5 + 0.15 * span, 19],
            ]
        )
        + [dx, dy, 0],
        [0, 0, 1],
        f,
        debug,
    )
    segment(
        demo,
        left,
        "bottom",
        grip,
        [
            (47, -3, 0),
            (54, -2, 1),
            (55, -1, 1),
            (59, f, 1),
            (release, f, 1),
            (release + 4, -3, 1),
            (release + 9, -3, 0),
        ],
    )
    left[:, :3] += (
        rotation(demo.part_pose("bottom")[1]).apply([0, deep * 0.001, 0])
        * np.interp(np.arange(len(path)), [61, 75, 141, 145], [0, 1, 1, 0])[:, None]
    )
    top = grasp(
        r,
        demo,
        right,
        "top",
        60,
        [[-90, 29, -24], [-87, 5, -12], [-88, 5, -36]],
        [-0.15, -1, 0],
        g,
        debug,
    )
    segment(
        demo,
        right,
        "top",
        top,
        [
            (48, -3, 0),
            (56, -3, 1),
            (57, -1, 1),
            (60, g, 1),
            (69, g, 1),
            (72, -3, 1),
            (78, -3, 0),
        ],
    )
    edge = grasp(
        r,
        demo,
        right,
        "top",
        99,
        np.array([[-86, 7, -21], [-83, 29, -13]]) + [dxr, -0.15 * dxr, 0],
        [0.15, 1, 0],
        g,
        debug,
    )
    segment(
        demo,
        right,
        "top",
        edge,
        [(88, -3, 0), (95, g, 1), (stop, g, 1), (128, -2, 0)],
        floor=floor,
        shift=shift,
    )
    _, rq = demo.part_pose("top")
    right[:, :3] += (
        rotation(rq).apply([-1, 0, 0])
        * np.interp(np.arange(len(path)), [70, 76, 84, 89], [0, 0.017, 0.017, 0])[
            :, None
        ]
    )
    return path


def transfer(
    task,
    path,
    force=16,
    center=-38,
    span=17,
    y=-3,
    z=-17,
    delay=1,
    drift=9,
    keep=419,
    thumb=0,
    j=154,
):
    demo = task.demo
    m = mj.MjModel.from_xml_path(str(task.scene_xml))
    h = Hand(m, "right")
    right = path[:, 1]
    pts = np.array(
        [[0, 13, thumb], [span, -13 - 0.15 * span, 0], [-span, -13 + 0.15 * span, 0]]
    ) + [center, y - 0.15 * center - 5, z]
    grip = grasp(h, demo, right, "bottom", j, pts, [-0.15, -1, 0], force)
    segment(
        demo,
        right,
        "bottom",
        grip,
        [
            (130, -5, 0),
            (135 + delay, -3, 1),
            (139 + delay, force, 1),
            (keep, force, 1),
            (keep + 5, -3, 0),
        ],
    )
    _p, q = demo.part_pose("bottom")
    offset = rotation(q).apply([0, 0, drift * 0.001])
    right[:, :3] += (
        offset
        * np.interp(np.arange(len(path)), [129, 134, 142, 150], [0, 1, 1, 0])[:, None]
    )
    return path


def second(
    task,
    path,
    force=13,
    x=-95,
    z=-21,
    spread=7,
    floor=22,
    shift=0,
    end=203,
    begin=157,
    depth=-8,
):
    demo = task.demo
    m = mj.MjModel.from_xml_path(str(task.scene_xml))
    h = Hand(m, "left")
    left = path[:, 0]
    pts = np.array([[0, -11, 0], [0, 11, spread], [0, 11, -spread]]) + [
        x,
        5 - 0.15 * x + depth,
        z,
    ]
    grip = grasp(h, demo, left, "top", 170, pts, [0.15, 1, 0], force)
    segment(
        demo,
        left,
        "top",
        grip,
        [
            (begin - 5, -4, 0),
            (begin, -3, 1),
            (begin + 4, force, 1),
            (end, force, 1),
            (end + 3, -3, 1),
            (end + 8, -3, 0),
        ],
        floor=floor,
        shift=shift,
    )
    return path


def finish(task, path, a3=11, x3=-97, z3=-25, floor=30, shift=5):
    demo = task.demo
    m = mj.MjModel.from_xml_path(str(task.scene_xml))
    l, r = [Hand(m, s) for s in task.hand_sides]
    left, right = path.transpose(1, 0, 2)

    def top(j, pts, n, f, keys, angle=26, lead=1):
        grip = grasp(l, demo, left, "top", j, pts, n, f)
        segment(demo, left, "top", grip, keys, floor=angle, shift=lead)

    pts = np.array([[0, -11, 0], [0, 11, 8], [0, 11, -8]]) + [x3, 5 - 0.15 * x3, z3]
    top(
        347,
        pts,
        [0.15, 1, 0],
        a3,
        [(316, -3, 0), (322, -2, 1), (328, a3, 1), (364, a3, 1), (370, -3, 0)],
        floor,
        shift,
    )
    top(
        405,
        [[-69, 14, 19], [-59, 13, -51], [-83, 16, -51]],
        [0, 0, -1],
        13,
        [
            (368, -3, 0),
            (377, -2, 1),
            (383, 13, 1),
            (498, 13, 1),
            (505, -3, 1),
            (513, -3, 0),
        ],
    )
    body = grasp(
        r,
        demo,
        right,
        "bottom",
        455,
        [[-71, 19, -20], [-76, -4, -9], [-61, -8, -32]],
        [-0.15, -1, 0],
        13,
    )
    segment(
        demo,
        right,
        "bottom",
        body,
        [(426, -3, 0), (432, -2, 1), (438, 13, 1), (479, 13, 1), (488, -2, 0)],
    )
    other = grasp(
        r,
        demo,
        right,
        "bottom",
        535,
        [[-57, 4, -52], [-71, 6, 20], [-42, 2, 20]],
        [0, 0, 1],
        15,
    )
    segment(
        demo,
        right,
        "bottom",
        other,
        [(491, -3, 0), (500, -1, 1), (505, 15, 1), (563, 15, 1), (571, -2, 0)],
    )
    top(
        547,
        [[-48, 11, -52], [-46, 11, 19]],
        [0, 0, 1],
        11,
        [(515, -2, 0), (525, -1, 1), (530, 11, 1), (571, 11, 1), (580, -2, 0)],
    )
    last = grasp(
        r,
        demo,
        right,
        "bottom",
        608,
        [[-57, 16, -20], [-42, -6, -24], [-75, -1, -29]],
        [-0.15, -1, 0],
        18,
    )
    segment(
        demo,
        right,
        "bottom",
        last,
        [
            (566, -2, 0),
            (572, -1, 1),
            (576, 18, 1),
            (667, 18, 1),
            (676, -3, 1),
            (682, -3, 0),
        ],
    )
    top(
        660,
        [[-86, 28, -24], [-88, 4, -16], [-85, 4, -36]],
        [-0.15, -1, 0],
        5,
        [
            (637, -3, 0),
            (647, -3, 1),
            (654, 5, 1),
            (669, 5, 1),
            (674, -3, 1),
            (681, -3, 0),
        ],
    )
    return path


def generate(task, base):
    path = transfer(
        task, modify(task, base), 21, -44, 10, -2, -29, 0, 13, keep=421, thumb=0, j=160
    )
    path = second(task, path, 11, -91, -30, 7, 22, 0, end=199, begin=157, depth=-3)
    return finish(task, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("plan.npy")
    )
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    np.save(args.output, generate(task, build(task)))
