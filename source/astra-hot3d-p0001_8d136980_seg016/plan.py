from pathlib import Path

import mujoco as mj
import numpy as np
from grasp import bounded, grasp, meshes
from ik import BODIES, TIPS, Scene, quat, rot
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp


def mix(t: int, a: float, b: float) -> float:
    return np.clip((t - a) / (b - a), 0, 1)


def blend(x: np.ndarray, y: np.ndarray, t: float) -> np.ndarray:
    z = x + t * (y - x)
    rx, ry = R.from_rotvec([x[3:6], y[3:6]])
    z[3:6] = (rx * R.from_rotvec((rx.inv() * ry).as_rotvec() * t)).as_rotvec()
    return z


def hold(a: Scene, x: np.ndarray, i: int, offset: list) -> np.ndarray:
    z = x.copy()
    z[:3] = a.p[i] + a.r[i].apply(x[:3] + np.array(offset) * 0.001)
    z[3:6] = (a.r[i] * R.from_rotvec(x[3:6])).as_rotvec()
    return z


def table_pose(a: Scene, x: np.ndarray, goal: np.ndarray, mesh: dict) -> np.ndarray:
    # Keep the lowest vertex of each resting left-hand link above the tabletop.
    for _ in range(22):
        y = a.fk(0, x)
        w = np.ones(21)
        w[TIPS] = 2.5
        jac = np.vstack([a.derivative(0, b, p) for b, p in zip(BODIES, y)])
        mat = jac * w.repeat(3)[:, None]
        rhs = ((goal - y) * w[:, None]).ravel()
        for b, v in mesh.items():
            vertices = v @ a.d.xmat[b].reshape(3, 3).T + a.d.xpos[b]
            p = vertices[vertices[:, 2].argmin()]
            if p[2] < 0.752:
                mat = np.vstack((mat, 8 * a.derivative(0, b, p)[2]))
                rhs = np.r_[rhs, 8 * (0.752 - p[2])]
        dx = 0.35 * bounded(
            mat, rhs, np.r_[[-np.inf] * 6, a.lo - x[6:]], np.r_[[np.inf] * 6, a.hi - x[6:]]
        )
        x[:3] += dx[:3]
        x[3:6] = (R.from_rotvec(x[3:6]) * R.from_rotvec(dx[3:6])).as_rotvec()
        x[6:] += dx[6:]
    return x


def postures(a: Scene) -> tuple[np.ndarray, np.ndarray]:
    """Stage the first lift, left-hand support and right-hand regrasp at 30 Hz."""
    (r, u), (l, v), (z, w) = [grasp(a, k) for k in range(3)]
    poses, forces = [], []
    mesh = meshes(a, 0)
    weights = np.ones(21)
    weights[TIPS] = 2.5
    for i in range(len(a.p)):
        approach = 1 - mix(i, 21, 27)
        leave = mix(i, 44, 51)
        left = hold(a, l, i, [-35 * (approach + leave), 0, 0])
        left[6:] -= (approach + leave) * v * 2
        left[6 + 18] -= 0.2
        if i < 24 or i > 46:
            free = a.solve(0, a.h[0, i], weights, 16)
            free[2] += 0.009
            if i >= 54:
                free = table_pose(a, free, a.h[0, i], mesh)
            left = blend(left, free, 1 - mix(i, 18, 24.5) + mix(i, 46, 53))
        out = mix(i, 28, 33)
        incoming = 1 - mix(i, 38, 44)
        first = hold(a, r, min(i, 30), [12 * out, 0, 50 * out])
        first[6:] -= u * (out * 3 + (1 - mix(i, 0, 3)) * 0.7)
        last = hold(a, z, max(i, 41), [9 * incoming - 3, 21 * incoming - 3, -3 - 10 * incoming])
        last[6:] -= w * incoming * 2.5
        # Delay thumb closure until the opposing fingers reach the other face.
        opening = mix(i, 35, 39) * (1 - mix(i, 41, 44))
        last[6 + 4] -= 0.58 * opening
        last[6 + 1] -= 0.12 * opening
        relax = 1 - mix(i, 53, 72)
        last[19:23] -= relax * np.array([0.18, 0.09, 0.32, 0.39])
        last[24:28] -= relax * np.array([0.22, 0.04, 0.38, 0.27])
        if i >= 98:
            flex = a.solve(1, a.local[1, i], weights, 12)
            last[6 + 13 :] += mix(i, 99, 105) * (flex[6 + 13 :] - last[6 + 13 :]) * 0.35
            last = blend(last, a.solve(1, a.h[1, i], weights, 16), mix(i, 101, 105))
        right = blend(first, last, mix(i, 29, 43))
        if 30 <= i <= 42:
            free = a.solve(1, a.h[1, i], weights, 16)
            strength = mix(i, 30, 34) * (1 - mix(i, 38, 42))
            right[6:] += strength * (free[6:] - right[6:])
            tips = a.fk(1, right)[TIPS].mean(0)
            right[:3] += strength * (a.h[1, i, TIPS].mean(0) - tips)
            right = blend(right, free, 0.63 * strength)
        poses.append([left, right])
        forces.append(
            [
                v * mix(i, 25, 28) * (1 - mix(i, 44, 46)),
                u * mix(i, 0, 2) * (1 - mix(i, 27, 29)) + w * mix(i, 42, 45) * (1 - mix(i, 99, 103)),
            ]
        )
    return np.array(poses), np.array(forces)


def sample(poses: np.ndarray, width: float):
    t = np.arange(len(poses))
    ticks = np.arange(t[-1] * 10 + 1) * 0.1

    def smooth(y):
        return gaussian_filter1d(y, width * 10, axis=0, mode="nearest")

    p = smooth(np.array([np.interp(ticks, t, col) for col in poses.T]).T)
    q = Slerp(t, R.from_rotvec(poses[:, 3:6]))(ticks).as_quat()
    signs = np.cumprod(np.r_[1.0, np.sign((q[:-1] * q[1:]).sum(1))])
    return np.c_[p[:, :3], quat(R.from_quat(smooth(q * signs[:, None]))), p[:, 6:]]


def inverse(a: Scene, q: np.ndarray, loads: np.ndarray):
    m, d = a.m, a.d
    dt = m.opt.timestep
    full = np.c_[np.tile(m.qpos0[:7], (len(q), 1)), q.reshape(len(q), -1)]
    dq = np.zeros((len(q), m.nv))
    for i in range(1, len(q)):
        mj.mj_differentiatePos(m, dq[i], dt, full[i - 1], full[i])
    cmd = q.copy()
    f = np.empty(m.nv)
    for i in range(len(q) - 1):
        d.qpos[:] = full[i]
        d.qvel[:] = dq[i]
        d.qacc[:] = (dq[i + 1] - dq[i]) / dt
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_comVel(m, d)
        # Compute the feedforward wrench without applying any external force.
        mj.mj_rne(m, d, 1, f)
        f += m.dof_armature * d.qacc
        mj.mj_passive(m, d)
        f[6:] -= d.qfrc_passive[6:]
        tau = f[6:].reshape(2, 28)
        v = dq[i, 6:].reshape(2, 28)
        cmd[i, :, :3] += (tau[:, :3] + 62.42 * v[:, :3]) / 300
        theta = (tau[:, 3:6] + 4.066 * v[:, 3:6]) / 20
        theta *= np.minimum(1.0, 2.86 / np.maximum(1.0, np.linalg.norm(theta, axis=1)))[:, None]
        cmd[i, :, 3:7] = quat(rot(q[i, :, 3:7]) * R.from_rotvec(theta))
        u = tau[:, 6:] - m.actuator_biasprm[:22, 2] * v[:, 6:]
        u += m.dof_frictionloss[12:34] * np.tanh(v[:, 6:] * 3)
        cmd[i, :, 7:] += u / m.actuator_gainprm[:22, 0] + loads[i]
    return cmd, dq[:, 6:].reshape(len(q), 2, 28)


def generate(task: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = Scene(task)
    poses, forces = postures(a)
    q = np.stack([sample(poses[:, s], 1.22) for s in range(2)], axis=1)
    q[:, :, 7:] = np.clip(q[:, :, 7:], a.lo + 0.0001, a.hi - 0.0001)
    loads = gaussian_filter1d(forces.repeat(10, axis=0)[5 : 5 + len(q)], 6, axis=0, mode="nearest")
    cmd, dq = inverse(a, q, loads)
    return q, dq, cmd
