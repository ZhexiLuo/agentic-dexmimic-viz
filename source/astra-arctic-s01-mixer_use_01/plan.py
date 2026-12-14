"""Bimanual differential IK and inverse dynamics for the free Sharpa hands."""

import argparse
from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, RotationSpline

MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
KEYS = np.array(
    [4, 6, 8, 9, 11, 13, 14, 15, 17, 19, 20, 21, 23, 25, 26, 27, 29, 32, 33, 34, 36]
)
FINGERS = np.r_[15:37, 44:66]
SIDES = ("left", "right")


def rotation(q: np.ndarray) -> Rotation:
    return Rotation.from_quat(np.roll(q, -1, axis=-1))


def quat(r: Rotation) -> np.ndarray:
    return np.roll(r.as_quat(), 1, axis=-1)


def reference(demo) -> np.ndarray:
    return np.stack([demo.hands[s].joints_m[:, MANO] for s in SIDES], axis=1).astype(
        float
    )


def alignment(points: np.ndarray) -> Rotation:
    z = points[:, 9] - points[:, 0]
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    y = points[:, 17] - points[:, 5]
    x = np.cross(y, z)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return Rotation.from_matrix(np.stack((x, np.cross(z, x), z), axis=2))


def grasp_goals(demo) -> np.ndarray:
    goals = reference(demo)
    frames = np.arange(len(goals))

    def anchor(h, part, window, tips, strength=1.0):
        p, r = demo.part_pose(part)
        R = rotation(r).as_matrix()
        w = strength * np.interp(frames, window, [0, 1, 1, 0])[:, None, None]
        target = np.array(tips) * 0.001 @ R.transpose(0, 2, 1) + p[:, None, :]
        goals[:, h, 4::4] += w * (target - goals[:, h, 4::4])

    anchor(
        0,
        "bottom",
        [49, 62, 130, 138],
        [[-19, -4, -53], [0, -19, 35], [-24, -8, 35], [-45, -6, 35], [-68, -8, 37]],
        0.68,
    )
    anchor(
        1,
        "top",
        [43, 56, 73, 91],
        [[60, 84, -56], [70, 107, 32], [63, 86, 42], [48, 71, 44], [29, 95, 36]],
        0.25,
    )
    anchor(
        1,
        "bottom",
        [127, 134, 189, 203],
        [[-99, 88, -61], [-98, 133, 37], [-96, 101, 41], [-95, 76, 42], [-99, 51, 42]],
        0.95,
    )
    anchor(
        0,
        "top",
        [138, 145, 177, 185],
        [[43, 62, -52], [60, 75, 45], [50, 45, 44], [45, 20, 28], [41, -15, 27]],
        0.78,
    )
    axis = rotation(demo.part_pose("bottom")[1]).as_matrix()
    change = np.interp(frames, [115, 119, 125, 130, 134], [0, 1, 1, 0.6, 0])
    goals[:, 1, 4] += change[:, None] * (axis @ np.array([0.01, 0.014, -0.035]))
    goals[:, 1, 8::4] += (
        change[:, None, None] * (axis @ np.array([0, 0.012, 0.012]))[:, None]
    )
    return goals


class Solver:
    def __init__(self, model: mj.MjModel):
        self.m = model
        model.geom_margin[52:] = 0.0015
        self.d = mj.MjData(model)
        self.ids = np.r_[KEYS, KEYS + 34]
        self.weight = np.ones((2, 21, 1))
        self.weight[:, 4::4] = 2.65
        self.reg = np.tile(np.r_[[0.45] * 3, [0.055] * 3, [0.019] * 22], 2)
        self.jac = np.empty((42, 3, model.nv))
        self.j1 = np.empty((3, model.nv))
        self.j2 = np.empty_like(self.j1)
        self.delta = np.zeros(model.nv)
        self.low, self.high = model.actuator_ctrlrange.T

    def step(self, goal: np.ndarray, prior: np.ndarray, rate: float) -> None:
        m, d = self.m, self.d
        mj.mj_fwdPosition(m, d)
        for j, b in enumerate(self.ids):
            mj.mj_jacBody(m, d, self.jac[j], None, b)
        err = ((goal - d.xpos[self.ids].reshape(2, 21, 3)) * self.weight).ravel()
        jac = (self.jac[:, :, 7:] * self.weight.reshape(-1, 1, 1)).reshape(-1, 56)
        extra = []
        gaps = []
        for c in d.contact:
            i, j = m.geom_bodyid[c.geom]
            if max(i, j) < 3:
                continue
            mj.mj_jac(m, d, self.j1, None, c.pos, i)
            mj.mj_jac(m, d, self.j2, None, c.pos, j)
            obj = min(i, j) in (1, 2)
            target = -0.0008 if obj else 0.0006
            if c.dist < target:
                extra.append(7 * c.frame[:3] @ (self.j2 - self.j1)[:, 7:])
                gaps.append(7 * (target - c.dist))
        if gaps:
            jac = np.vstack((jac, extra))
            err = np.r_[err, gaps]
        mj.mj_differentiatePos(m, self.delta, 1, d.qpos, prior)
        h = jac.T @ jac
        h.flat[::57] += self.reg**2 * 1.7
        rhs = jac.T @ err + self.reg**2 * self.delta[7:]
        self.delta[:7] = 0
        step = np.linalg.solve(h, rhs)
        idx = np.r_[6:28, 34:56]
        lo = self.low - d.qpos[FINGERS]
        hi = self.high - d.qpos[FINGERS]
        for _ in range(10):
            clamped = (step[idx] < lo) | (step[idx] > hi)
            if not clamped.any():
                break
            bound = idx[clamped]
            vals = np.clip(step[idx], lo, hi)[clamped]
            rhs -= h[:, bound] @ vals
            h[:, bound] = 0
            h[bound, :] = 0
            h[bound, bound] = 1
            rhs[bound] = vals
            step = np.linalg.solve(h, rhs)
        self.delta[7:] = step
        mj.mj_integratePos(m, d.qpos, self.delta, rate)
        d.qpos[FINGERS] = np.clip(d.qpos[FINGERS], self.low, self.high)

    def solve(self, demo) -> np.ndarray:
        goals = grasp_goals(demo)
        q = self.d.qpos
        q[FINGERS] = np.tile(
            [0.8, 0, 0.25, 0, 0.3]
            + [0.3, 0, 0.45, 0.25] * 3
            + [0.1, 0.3, 0, 0.45, 0.25],
            2,
        )
        path = []
        p, r = demo.part_pose("bottom")
        axes = [
            alignment(goals[:, 0]),
            alignment(goals[:, 1]) * Rotation.from_euler("z", np.pi),
        ]
        for i, goal in enumerate(goals):
            q[:3] = p[i]
            q[3:7] = r[i]
            q[7] = demo.arrays["joint_hinge_rad"][i]
            for h, b in enumerate([8, 37]):
                if i:
                    dr = axes[h][i] * axes[h][i - 1].inv()
                    q[b : b + 3] = goal[h, 0] + dr.apply(
                        q[b : b + 3] - goals[i - 1, h, 0]
                    )
                    q[b + 3 : b + 7] = quat(dr * rotation(q[b + 3 : b + 7]))
                else:
                    q[b : b + 3] = goal[h, 0]
                    q[b + 3 : b + 7] = quat(axes[h][i])
            prior = q.copy()
            for k in range(12 if i else 38):
                self.step(goal, prior, 0.48 if k < 8 else 0.18)
            path.append(q.copy())
        return np.stack(path)


def interpolate(q: np.ndarray) -> tuple:
    t = np.arange(len(q)) / 30
    ticks = np.arange((len(q) - 1) * 10 + 1) / 300
    q = q.copy()
    for b in [11, 40]:
        signs = np.sign((q[1:, b : b + 4] * q[:-1, b : b + 4]).sum(1))
        q[1:, b : b + 4] *= np.cumprod(signs)[:, None]
    q[:, 8:] = gaussian_filter1d(q[:, 8:], 1.05, axis=0, mode="nearest")
    s = CubicSpline(t, q)
    x = s(ticks)
    v = np.zeros((len(x), 63))
    a = np.zeros_like(v)
    for b, j in [(8, 7), (37, 35)]:
        r = RotationSpline(t, rotation(q[:, b + 3 : b + 7]))
        x[:, b + 3 : b + 7] = quat(r(ticks))
        for order, y in enumerate((v, a), 1):
            y[:, j : j + 3] = s(ticks, order)[:, b : b + 3]
            y[:, j + 3 : j + 6] = r(ticks, order)
            y[:, j + 6 : j + 28] = s(ticks, order)[:, b + 7 : b + 29]
    return x, v, a


def targets(m: mj.MjModel, path: np.ndarray) -> tuple:
    q, v, a = interpolate(path)
    d = mj.MjData(m)
    m.opt.gravity[:] = 0
    tau = np.empty_like(v)
    for i in range(len(q)):
        d.qpos[:] = q[i]
        d.qvel[:] = v[i]
        d.qacc[:] = a[i]
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_comVel(m, d)
        mj.mj_rne(m, d, 1, tau[i])
    tau[:, 7:] += m.dof_armature[7:] * a[:, 7:]
    out = q.copy()
    frames = np.arange(len(q)) / 10
    lift = np.interp(frames, [0, 55, 64, 549, 564, 637], [0, 0, 1, 1, 0, 0])
    for h, (b, j) in enumerate([(8, 7), (37, 35)]):
        linear = slice(j, j + 3)
        angular = slice(j + 3, j + 6)
        tau[:, j + 2] += lift * 3.8
        out[:, b : b + 3] += (tau[:, linear] + 62.42 * v[:, linear]) / 300
        offset = (tau[:, angular] + 4.07 * v[:, angular]) / 20
        out[:, b + 3 : b + 7] = quat(
            rotation(q[:, b + 3 : b + 7]) * Rotation.from_rotvec(offset)
        )
        f = slice(j + 6, j + 28)
        u = slice(h * 22, h * 22 + 22)
        ctrl = out[:, b + 7 : b + 29]
        ctrl += (
            tau[:, f]
            - m.actuator_biasprm[u, 2] * v[:, f]
            + m.dof_frictionloss[f] * np.tanh(4 * v[:, f])
        ) / m.actuator_gainprm[u, 0]
        strength = (
            np.interp(
                frames,
                [0, 45, 53, 76, 100, 114, 128, 134, 194, 202, 637],
                [0, 0, 0.5, 1, 1, 0, 0, 1.6, 1.6, 0.8, 0.8],
            )
            if h
            else np.interp(
                frames,
                [0, 51, 58, 131, 138, 142, 146, 174, 180, 190, 637],
                [0, 0, 1.2, 1.2, 0, 0, 1, 1, 0, 1, 1],
            )
        )
        ctrl += strength[:, None] * np.array(
            [0.10, 0, 0.10, 0, 0.12]
            + [0.07, 0, 0.12, 0.07] * 3
            + [0, 0.07, 0, 0.12, 0.07]
        )
        ctrl[:] = np.clip(ctrl, *m.actuator_ctrlrange[u].T)
    return q[:, 8:], out[:, 8:]


def build(task: Path, output: Path) -> None:
    t = h2r_io.load_task(task)
    m = mj.MjModel.from_xml_path(str(t.scene_xml))
    path = Solver(m).solve(t.demo)
    q, cmd = targets(m, path)
    np.savez(output, path=path, q=q, cmd=cmd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.task, args.output)
