import mujoco as mj
import numpy as np
from grasp import R, Scene, grasp, quat, rotation
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import RotationSpline


def mix(a, b, f):
    return a + f * (b - a)


def smooth(t, start, end):
    u = np.clip((t - start) / (end - start), 0, 1)
    return u * u * (3 - 2 * u)


def blend(a, b, f):
    u = mix(a, b, f)
    r, v = R.from_rotvec(a[3:6]), R.from_rotvec(b[3:6])
    u[3:6] = (r * R.from_rotvec(f * (r.inv() * v).as_rotvec())).as_rotvec()
    return u


def compose(p, r, x):
    return np.r_[p + r.apply(x[:3]), (r * R.from_rotvec(x[3:6])).as_rotvec(), x[6:]]


def pressure(s, h, x, contacts):
    m, d = s.model, s.data
    s.forward(h, x)
    mj.mj_forward(m, d)
    forces = [20, 6, 6, 5, 3] if not h else [23, 9, 8, 6]
    # Map inward normal forces to a finger position preload through J transpose.
    tau = np.zeros(22)
    for (g, parts, _, _), force in zip(contacts, forces):
        _, n, j = s.closest(h, g, parts)
        jac = s.jac(h, m.geom_bodyid[j], s.near)
        tau -= force * n @ jac[:, 6:]
    return tau / m.actuator_gainprm[:22, 0]


def free(s, h, times):
    out = {}
    for i in times:
        target = s.hand[h, i].copy()
        if h and i < 18:
            target[:, 2] = np.maximum(target[:, 2], 0.454)
        out[i] = s.solve(h, target, steps=20)
    return out


def keyframes(s, h):
    x, contacts = grasp(s, h)
    dq = pressure(s, h, x, contacts)
    frames = []
    if not h:
        start = x.copy()
        start[2] -= 0.012
        finish = free(s, 0, range(176, 217))
        for i in range(217):
            a = blend(start, x, smooth(i, 6, 21))
            a[2] += 0.005 * smooth(i, 16, 28) * (1 - smooth(i, 125, 150))
            a[6:] += dq * smooth(i, 9, 16) * (1 - smooth(i, 164, 169))
            a[6:] -= (
                np.array([0.09, 0.1, 0.12, 0, -0.04] + [0.17, 0, 0.24, 0.06] * 3 + [0, 0.16, 0, 0.25, 0.03])
                * 0.35
                * smooth(i, 166, 171)
            )
            align = smooth(i, 125, 150) * (1 - smooth(i, 164, 172))
            a[:3] += np.array([0.003, 0.008, -0.016]) * align
            y = compose(s.p[i], s.rot[i], a)
            if i >= 176:
                y = blend(y, finish[i], smooth(i, 174, 180))
            frames.append(y)
    else:
        pre = free(s, 1, range(161))
        for i in range(217):
            a = x.copy()
            a[6:] += dq * smooth(i, 159, 165) * (1 - 0.44 * smooth(i, 192, 199))
            a[6:] -= np.array(
                [0.08, 0.12, 0.06, 0.08, 0.03] + [0.13, 0, 0.17, 0.06] * 3 + [0, 0.14, 0, 0.16, 0.05]
            ) * (1 - smooth(i, 157, 162))
            a[0] += 0.006
            a[1] += 0.014 * smooth(i, 165, 174) + 0.009 * smooth(i, 195, 216)
            a[2] -= 0.002
            # Counter the pitch acquired during transfer, rotating around the handle.
            pivot = np.array([-0.057, 0.056, 0.004])
            correction = R.from_rotvec(np.array([-0.15, 0.1, 0.315]) * smooth(i, 172, 188))
            a = compose(pivot - correction.apply(pivot), correction, a)
            a[0] -= 0.007 * smooth(i, 191, 213)
            a[2] += 0.004 * smooth(i, 192, 212)
            if i >= 188:
                target = s.local[1, i].copy()
                curl = s.solve(h, target, a, reg=np.r_[[10.0] * 19, [0.005] * 9], steps=12)
                a[-9:] = mix(a[-9:], curl[-9:], smooth(i, 188, 199))
            a[0] -= 0.033 * (1 - smooth(i, 151, 160))
            y = compose(s.p[i], s.rot[i], a)
            if i <= 160:
                y = blend(pre[i], y, smooth(i, 151, 160))

            frames.append(y)
    return np.array(frames)


def path(k):
    t = np.arange(217) / 30
    tt = np.arange(2161) / 300
    v = gaussian_filter1d(k, 1.25, axis=0, mode="nearest")
    p = CubicSpline(t, v[:, :3])(tt)
    q = quat(R.from_rotvec(k[:, 3:6]))
    # Choose a continuous quaternion sign before smoothing.
    q *= np.cumprod(np.r_[1, np.sign((q[1:] * q[:-1]).sum(1))])[:, None]
    r = RotationSpline(t, rotation(gaussian_filter1d(q, 1.4, axis=0, mode="nearest")))(tt)
    f = CubicSpline(t, v[:, 6:])(tt)
    vel = np.gradient(p, 1 / 300, axis=0)
    omega = (r[1:] * r[:-1].inv()).as_rotvec() * 300
    omega = np.vstack([omega, omega[-1]])
    return np.c_[
        p,
        quat(r),
        f,
        vel,
        omega,
        np.gradient(vel, 1 / 300, axis=0),
        np.gradient(omega, 1 / 300, axis=0),
        np.gradient(f, 1 / 300, axis=0),
    ]


def build(task):
    s = Scene(task)
    return np.stack([path(keyframes(s, h)) for h in [0, 1]], axis=1)
