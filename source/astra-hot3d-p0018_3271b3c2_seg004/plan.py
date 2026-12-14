import argparse
from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

ORDER = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
TIPS = np.arange(4, 21, 4)
CENTER = np.array([-0.01266, 0, -0.01847])
SIDES = ["left", "right"]


def bodies(model: mj.MjModel, side: str) -> np.ndarray:
    names = ["hand_C_MC"]
    for f in ["thumb", "index", "middle", "ring", "pinky"]:
        chain = ["MC", "PP", "DP"] if f == "thumb" else ["PP", "MP", "DP"]
        names.extend(f + "_" + link for link in chain + ["fingertip"])
    return np.array([model.body(side + "_" + n).id for n in names])


def rot(q):
    return R.from_quat(q, scalar_first=True)


def quat(r):
    return r.as_quat(scalar_first=True)


class IK:
    def __init__(self, task: Path) -> None:
        self.m = mj.MjModel.from_xml_path(str(task / "scene.xml"))
        self.d = mj.MjData(self.m)
        demo = h2r_io.load_task(task).demo
        p, q = demo.part_pose("target")
        self.obj = np.c_[p, q]
        self.r = rot(q).as_matrix()
        self.center = p + self.r @ CENTER
        self.hands = np.stack([demo.hands[s].joints_m[:, ORDER] for s in SIDES])
        self.local = (self.hands - self.center[:, None]) @ self.r
        self.ids = np.stack([bodies(self.m, s) for s in SIDES])
        self.m.geom_margin[:] = 0.001
        self.neutral = np.array(
            [1.0, 0, 0.45, 0, 0.3] + [0.6, 0, 0.65, 0.25] * 3 + [0.12, 0.6, 0, 0.65, 0.25]
        )
        self.low, self.high = self.m.jnt_range[2:24].T
        self.d.qpos[7:] = np.tile(np.r_[0, 0, 0, 1, 0, 0, 0, self.neutral], 2)
        mj.mj_forward(self.m, self.d)
        self.zero = self.d.xpos[self.ids].copy()

    def init(self, h, target):
        src = self.zero[h]
        a = R.align_vectors(target - target.mean(0), src - src.mean(0))[0]
        return np.r_[target.mean(0) - a.apply(src.mean(0)), quat(a), self.neutral]

    def solve(
        self, h: int, target: np.ndarray, pose: np.ndarray, prev: np.ndarray | None = None, steps: int = 25
    ) -> np.ndarray:
        """Fit weighted landmarks with a soft penalty on closing contact gaps."""
        m, d = self.m, self.d
        ids = self.ids[h]
        v = 6 + 28 * h
        start = 7 + 29 * h
        x = d.qpos[start : start + 29]
        x[:] = self.init(h, target) if prev is None else prev
        d.qpos[:7] = pose
        weights = np.ones(21)
        weights[TIPS] = 2.8
        jac = np.empty((21, 3, m.nv))
        reg = np.r_[[0.5] * 3, [0.035] * 3, [0.014] * 22]
        for k in range(steps):
            mj.mj_fwdPosition(m, d)
            for j, b in enumerate(ids):
                mj.mj_jacBody(m, d, jac[j], None, b)
            A = (jac[:, :, v : v + 28] * weights[:, None, None]).reshape(-1, 28)
            b = ((target - d.xpos[ids]) * weights[:, None]).ravel()
            H = A.T @ A + np.diag(reg**2)
            g = A.T @ b
            g[6:] += 0.006**2 * (self.neutral - x[7:])
            # Linearize signed separation along each active contact normal.
            for c in d.contact:
                b1, b2 = m.geom_bodyid[c.geom]
                if not (ids[0] <= b1 <= ids[-1] or ids[0] <= b2 <= ids[-1]):
                    continue
                normal = c.frame[:3]
                mj.mj_jac(m, d, jac[0], None, c.pos, b1)
                mj.mj_jac(m, d, jac[1], None, c.pos, b2)
                J = normal @ (jac[1] - jac[0])[:, v : v + 28]
                H += 30 * np.outer(J, J)
                g += 30 * (0.0003 - c.dist) * J
            step = np.linalg.solve(H, g)
            for _ in range(4):
                violation = x[7:] + step[6:] - np.clip(x[7:] + step[6:], self.low, self.high)
                active = np.where(abs(violation) > 1e-6)[0] + 6
                if not len(active):
                    break
                H[active, active] += 0.3
                g[active] += 0.3 * (step[active] - violation[active - 6])
                step = np.linalg.solve(H, g)
            dq = np.zeros(m.nv)
            dq[v : v + 28] = step * min(0.78, 0.28 / abs(step).max())
            mj.mj_integratePos(m, d.qpos, dq, 1.0)
            x[7:] = np.clip(x[7:], self.low, self.high)
        return x.copy()


def smooth(q, sigma):
    q = q.copy()
    q[:, 3:7] *= np.r_[1, np.cumprod(np.sign((q[1:, 3:7] * q[:-1, 3:7]).sum(1)))][:, None]
    q = gaussian_filter1d(q, sigma, axis=0, mode="nearest")
    q[:, 3:7] = quat(rot(q[:, 3:7]))
    return q


def trajectory(ik: IK, h: int) -> np.ndarray:
    """Move opposite fingertips around the lip before seating the grasp."""
    poses = []
    for i, t in enumerate(ik.hands[h]):
        target = t.copy()
        flip = (h == 0 and 54 <= i <= 124) or (h == 1 and i >= 84)
        normal = ik.r[i, :, 1] * (-1 if flip else 1)
        target[TIPS] += np.array([0.009, -0.009, -0.009, -0.009, -0.006])[:, None] * normal
        if h == 0 and i < 18:
            offset = np.interp(i, [0, 4, 8, 12, 17], [0.002, 0.018, 0.021, 0.013, 0])
            target[8::4] += ik.r[i] @ np.array([offset, -0.5 * offset, 0.32 * offset])
        radius = ik.local[h, i, TIPS].copy()
        radius[:, 1] = 0
        radius /= np.linalg.norm(radius, axis=1, keepdims=True)
        stretch = np.interp(
            i,
            *np.array(
                [(0, 0), (62, 0), (69, 1), (112, 1), (119, 0), (135, 0), (144, 1), (192, 1)]
                if h == 0
                else [(0, 0), (24, 0), (39, 1), (67, 1), (74, 0), (100, 0), (108, 1), (149, 1), (155, 0)]
            ).T,
        )
        target[TIPS] += (
            stretch
            * (radius @ ik.r[i].T)
            * np.array([0.012, -0.010, -0.012, -0.010, -0.005])[:, None]
            * (-1 if flip else 1)
        )
        if h == 0 and 49 <= i <= 62:
            offset = np.interp(i, [49, 53, 56, 58, 62], [0, 0.013, 0.030, 0.014, 0])
            target[4] += ik.r[i] @ (radius[0] * offset - [0, offset * 0.86, 0])
        prev = None
        if i and i not in ([53, 125] if h == 0 else [83]):
            prev = poses[-1].copy()
            prev[:3] += t[TIPS].mean(0) - ik.hands[h, i - 1, TIPS].mean(0)
        poses.append(ik.solve(h, target, ik.obj[i], prev, 45 if prev is None else 9))
    return smooth(np.array(poses), 1.65)


def control(ik: IK, h: int, q: np.ndarray) -> np.ndarray:
    """Invert the wrist servos and map a pinch load through fingertip Jacobians."""
    t = np.arange(len(q))
    r = rot(q[:, 3:7])
    vel = np.gradient(q, axis=0) * 30
    acc = np.gradient(vel, axis=0) * 30
    w = (r[:-1].inv() * r[1:]).as_rotvec() * 30
    w = (w[np.maximum(t - 1, 0)] + w[np.minimum(t, len(w) - 1)]) / 2
    dw = np.gradient(w, axis=0) * 30
    u = q.copy()
    u[:, :3] += 0.207 * vel[:, :3] + 0.0106 * acc[:, :3]
    u[:, 3:7] = quat(r * R.from_rotvec(0.202 * w + 0.0103 * dw))
    m, d = ik.m, ik.d
    kp = m.actuator_gainprm[:22, 0]
    u[:, 7:] += (
        -m.actuator_biasprm[:22, 2] * vel[:, 7:] + m.dof_frictionloss[12:34] * np.tanh(vel[:, 7:] * 4)
    ) / kp
    load = np.interp(
        t,
        *np.array(
            [
                (0, 0),
                (10, 0),
                (16, 1),
                (40, 1),
                (47, 0),
                (59, 0),
                (65, -1),
                (112, -1),
                (119, 0),
                (134, 0),
                (144, 1),
                (192, 1),
            ]
            if h == 0
            else [(0, 0), (8, 1), (69, 1), (75, 0), (100, 0), (107, -1), (150, -1), (156, 0)]
        ).T,
    )
    J = np.empty((3, m.nv))
    for i, x in enumerate(q):
        d.qpos[7 + h * 29 : 36 + h * 29] = x
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        grip = np.interp(
            i,
            *np.array(
                [(0, 1), (55, 1), (65, 2.5), (115, 2.5), (125, 1), (136, 1), (146, 2.5), (192, 2.5)]
                if h == 0
                else [
                    (0, 1),
                    (24, 1),
                    (40, 2.5),
                    (72, 2.5),
                    (80, 1),
                    (98, 1),
                    (106, 2.5),
                    (150, 2.5),
                    (155, 1),
                ]
            ).T,
        )
        for index, f in zip(TIPS, [-4, 1, 1, 1, 1]):
            mj.mj_jacBody(m, d, J, None, ik.ids[h, index])
            radial = ik.local[h, i, index].copy()
            radial[1] = 0
            normal = ik.r[i] @ ([0, 1, 0] - 0.32 * radial / np.linalg.norm(radial))
            u[i, 7:] += grip * load[i] * f * (normal @ J[:, 12 + h * 28 : 34 + h * 28]) / kp
    u[:, 7:] = u[:, 7:].clip(ik.low, ik.high)
    return u


def lock(ik, q, h, anchor, a, b, c, d, shift=0):
    """Blend into a rigid object-relative grip and back to motion tracking."""
    x = q[anchor, h].copy()
    r = rot(ik.obj[:, 3:])
    delta = r * r[anchor].inv()
    pose = delta * rot(x[3:7])
    center = ik.center + delta.apply(x[:3] - ik.center[anchor])
    toward = ik.local[h, anchor, TIPS].mean(0)
    toward[1] = 0
    center += r.apply(toward / np.linalg.norm(toward)) * shift
    s = np.interp(np.arange(len(q)), [a, b, c, d], [0, 1, 1, 0])[:, None]
    old = rot(q[:, h, 3:7])
    q[:, h, :3] += s * (center - q[:, h, :3])
    q[:, h, 3:7] = quat(old * R.from_rotvec(s * (old.inv() * pose).as_rotvec()))
    q[:, h, 7:] += s * (x[7:] - q[:, h, 7:])


def tilt(ik, q, h, start, finish, end, angles):
    t = np.arange(len(q))
    ramp = np.interp(t, [start, finish, end, end + 7], [0, 1, 1, 0])[:, None]
    delta = rot(ik.obj[:, 3:]) * R.from_rotvec(ramp * np.radians(angles)) * rot(ik.obj[:, 3:]).inv()
    center = ik.hands[h, :, TIPS, :].mean(0)
    q[:, h, :3] = center + delta.apply(q[:, h, :3] - center)
    q[:, h, 3:7] = quat(delta * rot(q[:, h, 3:7]))


def plan(task: Path) -> None:
    ik = IK(task)
    q = np.stack([trajectory(ik, h) for h in range(2)], 1)
    lock(ik, q, 1, 41, 19, 31, 69, 77, -0.013)
    lock(ik, q, 0, 105, 59, 67, 104, 114, -0.012)
    lock(ik, q, 1, 111, 99, 107, 151, 159, -0.006)
    tilt(ik, q, 1, 109, 122, 151, [0, 13, -13])
    lock(ik, q, 0, 162, 136, 145, 192, 200)
    q[:, 1] = smooth(q[:, 1], 0.95)
    u = np.stack([control(ik, h, q[:, h]) for h in range(2)], 1)
    u[:79, 1, 7:] = q[:79, 1, 7:] + 1.15 * (u[:79, 1, 7:] - q[:79, 1, 7:])
    u[94:155, 1, 7:] = q[94:155, 1, 7:] + 1.8 * (u[94:155, 1, 7:] - q[94:155, 1, 7:])
    g = 0.8 * np.interp(np.arange(58), [0, 43, 50, 57], [1, 1, -0.35, -0.35])[:, None]
    u[60:118, 0, 7:] = q[60:118, 0, 7:] + g * (u[60:118, 0, 7:] - q[60:118, 0, 7:])
    np.savez(Path(__file__).with_name("plan.npz"), q=q, u=u, obj=ik.obj)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    plan(parser.parse_args().task)
