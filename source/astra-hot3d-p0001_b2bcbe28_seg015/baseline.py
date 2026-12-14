"""Initial tracking policy used during pickup search."""

import mujoco as mj
import numpy as np
from plan import ORDER, Hand, R, interp, quat, rotation, sample


def track(t, m, k):
    demo = t.demo
    p, q = demo.part_pose("target")
    rot = rotation(q).as_matrix()
    world = demo.hands[t.hand_sides[k]].joints_m[:, ORDER]
    ref = (world - p[:, None]) @ rot
    hand = Hand(m, k)
    frames = np.arange(len(p))
    targets = ref.copy()
    if not k:
        a = np.array([[82, 0, -52], [54, -2, -68], [53, 1, -46], [52, 6, -24]])
        b = np.array([[71, -14, -50], [53, 8, -65], [57, 12, -43], [62, 18, -22]])
        c = np.array([[68, -15, -50], [60, 19, -66], [65, 20, -44], [74, 21, -22]])
        targets[:, 4:17:4] = (
            interp(frames, [8, 20, 52, 72], np.array([a, b, c, c]).reshape(4, -1)).reshape(-1, 4, 3)
            * 0.001
        )
    else:
        a = np.array([[-66, -16, -50], [-63, 18, -58], [-79, 14, -38]])
        targets[56:, 4:13:4] = a * 0.001
    poses = []
    x = None
    for i, goal in enumerate(targets):
        if k and i < 56:
            goal = world[i]
        if k and i == 56:
            x = None
        x = hand.fit(goal, x, iterations=32 if x is None else 6)
        u = x.copy()
        if not k or i >= 56:
            u[:3] = p[i] + rot[i] @ u[:3]
            u[3:7] = quat(rotation(q[i]) * rotation(u[3:7]))
        if poses and u[3:7] @ poses[-1][3:7] < 0:
            u[3:7] *= -1
        poses.append(u)
    return np.array(poses)


def controls(m, states):
    v = np.empty((len(states), m.nv))
    dt = m.opt.timestep
    for i in range(len(v) - 1):
        mj.mj_differentiatePos(m, v[i], dt, states[i], states[i + 1])
    v[-1] = v[-2]
    acc = np.gradient(v, dt, axis=0)
    s = mj.MjData(m)
    u = states[:, 7:].reshape(-1, 2, 29).copy()
    mj_force = np.empty(m.nv)
    for i, pos in enumerate(states):
        s.qpos[:] = pos
        s.qvel[:] = v[i]
        mj.mj_kinematics(m, s)
        mj.mj_comPos(m, s)
        mj.mj_comVel(m, s)
        s.qacc[:] = acc[i]
        mj.mj_rne(m, s, 1, mj_force)
        for k in range(2):
            j = 6 + 28 * k
            a = 22 * k
            servo = m.actuator_biasprm[a : a + 22]
            f = mj_force[j : j + 28].copy()
            vel = v[i, j : j + 28]
            f[2] -= 9.81 * m.body_subtreemass[2 + 34 * k]
            f[3:6] -= np.cross(
                s.subtree_com[2 + 34 * k] - pos[7 + 29 * k : 10 + 29 * k],
                [0.0, 0.0, 9.81 * m.body_subtreemass[2 + 34 * k]],
            ) @ s.xmat[2 + 34 * k].reshape(3, 3)
            u[i, k, :3] += (f[:3] + 62.42 * vel[:3]) / 300
            u[i, k, 3:7] = quat(
                rotation(u[i, k, 3:7]) * R.from_rotvec((f[3:6] + 4.066 * vel[3:6]) / 20)
            )
            u[i, k, 7:] += (f[6:] - servo[:, 2] * vel[6:]) / (-servo[:, 1])
    return u


def plan(t):
    m = mj.MjModel.from_xml_path(str(t.scene_xml))
    poses = [track(t, m, k) for k in range(2)]
    states = np.column_stack(
        (sample(np.column_stack(t.demo.part_pose("target"))), *[sample(p) for p in poses])
    )
    initial = np.array([p[0] for p in poses])
    return initial, states, controls(m, states)
