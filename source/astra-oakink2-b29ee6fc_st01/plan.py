"""Grasp planning and inverse dynamics for the mug and bowl demonstration."""

import argparse
from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from adjust import correct, correction, fingers
from ik import BASE, IK, TIPS, frame, quat, rot
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


def grasp(ik, ref):
    # Coordinates in millimeters in the upright mug frame.
    u0 = np.r_[
        [-66, 110, 2] + off,
        frame(-17).as_rotvec(),
        0.65,
        -0.13,
        0.6,
        -0.25,
        1.45,
        1.1,
        -0.02,
        1.62,
        1.15,
        1.48,
        0,
        1.65,
        1.25,
        1.49,
        0,
        1.65,
        1.25,
        0,
        0.8,
        0,
        1.28,
        1.3,
    ]
    g = ref[160].copy()
    g[4] = [-3, 32, 49]
    g[5:9] = [[21, 78, 32], [34, 34, 39], [10, 30, 37], [14, 54, 33]]
    g[9:13] = [[22, 79, 12], [18, 32, 10], [-13, 32, 10], [-21, 55, 10]]
    g[13:17] = [[19, 78, -10], [17, 32, -10], [-14, 32, -10], [-21, 55, -10]]
    g[17:21] = [[19, 79, -32], [42, 38, -31], [16, 35, -32], [13, 60, -33]]
    w = [
        0.2,
        0.2,
        0.3,
        0.4,
        1,
        0.4,
        0.7,
        1,
        0.8,
        0.6,
        2,
        2,
        1,
        0.6,
        2,
        2,
        1,
        0.5,
        0.5,
        0.5,
        0.7,
    ]
    reg = np.r_[[0.1] * 3, [8] * 3, [3] * 22]
    u = ik.solve(u0, g + off, w, reg, 0.3, 5)
    return ik.solve(u, g + off, w, reg, 0.3, 20)


def entry(ik, ref, u):
    # Pull the curled middle and ring fingers out of the handle, then reverse the path.
    path = [u]
    for j in range(93, 49, -1):
        f = np.clip((84 - j) / 18, 0, 1)
        a = min(1, f * 2)
        b = max(0, (f - 0.5) * 2)
        h = ref[j].copy()
        w = np.array(
            [
                0.5,
                0.3,
                0.3,
                0.3,
                1.4,
                0.65,
                0.65,
                0.7,
                1.25,
                0.55,
                0.5,
                0.5,
                1.4,
                0.55,
                0.5,
                0.5,
                1.4,
                0.45,
                0.4,
                0.4,
                1.3,
            ]
        )
        g = h.copy()
        g[[12, 16], :2] = [-20 + 9 * a + 30 * b, 55 - 23 * a]
        g[[11, 15], :2] = [-12 + 24 * a + 30 * b, 32 + 9 * b]
        g[[10, 14], :2] = [19 + 17 * a + 15 * b, 32 + 19 * b]
        g[[10, 11, 12, 14, 15, 16], 2] = [10] * 3 + [-10] * 3
        g[[8, 20], :2] = [12 + 7 * a + 15 * b, 55 - 2 * a + 9 * b]
        g[4] = [-4 - 6 * a - 6 * b, 32 + 7 * a + 16 * b, 47 + 6 * a + 3 * b]
        focus = np.clip((j - 57) / 9, 0, 1)
        inds = [4, 8, 10, 11, 12, 14, 15, 16, 20]
        extra = np.array([0.85, 1, 1.4, 2.4, 3, 1.4, 2.4, 3, 0.85]) * focus
        total = w[inds] + extra
        g[inds] = (h[inds] * w[inds, None] + g[inds] * extra[:, None]) / total[:, None]
        w[inds] = total
        reg = np.r_[[0.7] * 3, [42] * 3, [18] * 22]
        u = ik.solve(u, g + off, w, reg, 1.8 + 1 * b, 9, n=15)
        path.append(u)
    return np.array(path)[::-1]


off = np.array([0, 0, 803])


def follow(ik, u, ids):
    path = []
    w = np.ones(21)
    w[TIPS] = 2.2
    for i in ids:
        reg = np.r_[[0.32] * 3, [30] * 3, [10] * 22]
        u = ik.solve(u, ik.ref[i], w, reg, 3, 10, n=12)
        path.append(u)
    return np.array(path)


def left_path(task):
    ik = IK(task, "left")
    p, q = task.demo.part_pose("s10021")
    ref = (ik.ref - p[:, None] * 1000) @ rot(q).as_matrix()
    ik.d.qpos[:7] = [0, 0, 0.803, 1, 0, 0, 0]
    ik.d.qpos[9] = 2
    path = entry(ik, ref, grasp(ik, ref))
    f = np.arange(len(p))
    u = path[(f - 50).clip(0, len(path) - 1)]
    a = rot(q)
    a0 = Rotation.from_euler("z", a[0].as_euler("xyz")[2])
    a = Rotation.concatenate([a0] * 74 + [a[i] for i in range(74, len(f))])
    pos = p * 1000
    pos[:74] = pos[0]
    pos[:145, 2] = 803
    pos[:, 2] += np.interp(
        f,
        [0, 94, 103, 148, 190, 280, 360, 405, 425, 466],
        [0, 0, 5, 5, 8, 14, 8, 6, 0, 0],
    )
    u[:, :3] = pos + a.apply(u[:, :3] - off)
    u[:, 3:6] = (a * Rotation.from_rotvec(u[:, 3:6])).as_rotvec()
    ik = IK(task, "left")
    u[:50] = follow(ik, u[50], range(49, -1, -1))[::-1]
    return u


def right_path(task):
    ik = IK(task, "right")
    base = Rotation.from_euler("z", 100, degrees=True) * Rotation.from_matrix(
        BASE @ np.diag([-1, -1, 1])
    )
    u = np.r_[
        ik.ref[0, 0] + [90, -10, 30],
        base.as_rotvec(),
        0.8,
        0,
        0.6,
        0,
        0.5,
        [0.5, 0, 1, 0.5] * 3,
        0,
        0.5,
        0,
        1,
        0.5,
    ]
    ids = np.r_[np.arange(0, 466, 5), 466]
    u = follow(ik, u, [0] * 4)[-1]
    return CubicSpline(ids, follow(ik, u, ids))(np.arange(467))


def inverse(m, path):
    # Use MuJoCo's tangent space velocities for both free wrists.
    d = mj.MjData(m)
    qpos = np.tile(m.qpos0, (len(path), 1))
    for j in range(2):
        u = path[:, j]
        i = 14 + 29 * j
        qpos[:, i : i + 29] = np.c_[
            u[:, :3] / 1000, quat(Rotation.from_rotvec(u[:, 3:6])), u[:, 6:]
        ]
    vel = np.zeros((len(path), m.nv))
    for i in range(1, len(path) - 1):
        mj.mj_differentiatePos(m, vel[i], 2 / 30, qpos[i - 1], qpos[i + 1])
    acc = np.gradient(vel, 1 / 30, axis=0)
    force = np.empty_like(vel)
    for i in range(len(path)):
        d.qpos[:] = qpos[i]
        d.qvel[:] = vel[i]
        mj.mj_forward(m, d)
        d.qacc[:] = acc[i]
        mj.mj_rne(m, d, 1, force[i])
        force[i] -= d.qfrc_gravcomp
    return (
        qpos[:, 14:].reshape(-1, 2, 29),
        vel[:, 12:].reshape(-1, 2, 28),
        force[:, 12:].reshape(-1, 2, 28),
    )


def controls(task, path):
    m = mj.MjModel.from_xml_path(str(task.scene_xml))
    path = correction(path.copy(), task.demo)
    path = gaussian_filter1d(path, 2, axis=0, mode="nearest")
    q, v, force = inverse(m, path)
    target = q.copy()
    for j, servo in enumerate(task.robot.semantics["pose_servos"].values()):
        load = force[:, j].copy()
        if j == 0:
            weight = np.interp(
                np.arange(len(q)), [0, 80, 94, 408, 422, 466], [0, 0, 2.94, 2.94, 0, 0]
            )
            arm = task.demo.part_pose("s10021")[0] - q[:, j, :3]
            load[:, 2] += weight
            load[:, 3:6] += (
                rot(q[:, j, 3:7])
                .inv()
                .apply(np.cross(arm, np.c_[0 * weight, 0 * weight, weight]))
            )
        target[:, j, :3] += (
            v[:, j, :3] * servo["kd_translation"] + load[:, :3]
        ) / servo["kp_translation"]
        dr = (v[:, j, 3:6] * servo["kd_rotation"] + load[:, 3:6]) / servo["kp_rotation"]
        target[:, j, 3:7] = quat(rot(q[:, j, 3:7]) * Rotation.from_rotvec(dr))
        a = slice(j * 22, j * 22 + 22)
        gain = m.actuator_gainprm[a, 0]
        speed = v[:, j, 6:]
        friction = m.dof_frictionloss[18:40] * np.tanh(speed * 6)
        target[:, j, 7:] += (
            load[:, 6:] + friction - speed * m.actuator_biasprm[a, 2]
        ) / gain
    f = np.arange(len(q))
    grip = np.array(
        [
            0.02,
            0.06,
            0.08,
            0,
            0.04,
            0.10,
            0,
            0,
            0,
            0.04,
            -0.08,
            0.32,
            0.10,
            0.05,
            0.04,
            0.32,
            0.06,
            0,
            0.13,
            0,
            0,
            0,
        ]
    )
    target[:, 0, 7:] += (
        np.interp(f, [0, 86, 98, 421, 440, 466], [0, 0, 1, 1, 0.4, 0.4])[:, None] * grip
    )
    fingers(target)
    target[:, :, 7:] = target[:, :, 7:].clip(*m.actuator_ctrlrange[:22].T)
    grid = (np.arange(4661) + 3).clip(0, 4660) / 10
    out = CubicSpline(f, target)(grid)
    out[:, :, 3:7] /= np.linalg.norm(out[:, :, 3:7], axis=2, keepdims=True)
    return q, out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task")
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    path = np.stack([left_path(task), right_path(task)], axis=1)
    q, out = controls(task, path)
    out[3840:] = correct(np.load(Path(__file__).with_name("optimized.npy")), out[3840:])
    np.savez(Path(__file__).with_name("motion.npz"), initial=q[0], target=out)
