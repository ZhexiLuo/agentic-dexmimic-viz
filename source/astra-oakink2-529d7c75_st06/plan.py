import mujoco as mj
import numpy as np
from grasp import R, points, quat, rotation, solve
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d


def squeeze(m, q, force):
    d = mj.MjData(m)
    d.qpos[44:] = q
    mj.mj_forward(m, d)
    jac = np.empty((3, m.nv))
    tau = np.zeros(22)
    for i, w in zip(points(m)[4::4], [1, 0, -0.30, -0.40, -0.30]):
        mj.mj_jac(m, d, jac, None, d.xpos[i] + [0, 0, 0.008], i)
        tau += w * (jac[0, -22:] - 0.15 * jac[1, -22:])
    return q[7:] + tau * force / m.actuator_gainprm[-22:, 0]


def build(task):
    m = mj.MjModel.from_xml_path(str(task.scene_xml))
    demo = task.demo
    p, r = demo.part_pose(demo.part_order[0])
    rot = rotation(r) * rotation(r[0]).inv()
    hands = demo.hands["right"].joints_m[
        :, [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
    ]
    q, x = solve(m, hands[30])
    start = q.copy()
    start[2] += 0.016
    start[7 + 5] -= 0.13
    start[7 + 9] -= 0.17
    close, _ = solve(m, hands[30], 0.029, x)
    frame = np.arange(len(p))
    mix = lambda a, b: np.interp(frame, a, b)
    phase = mix(
        [0, 10, 25, 40, 70, 95, 120, 190, 208],
        [0, 0, 0.12, 0.23, 0.35, 0.65, 1, 1, 0.58],
    )
    first = mix([0, 4, 11], [1, 0.55, 0])
    effort = mix(
        [0, 8, 25, 40, 80, 105, 118, 190, 208], [0, 0, 1.4, 2.1, 3, 4.3, 7.5, 7.5, 3.5]
    )
    fingers = (1 - phase[:, None]) * squeeze(m, q, effort[:, None]) + phase[
        :, None
    ] * squeeze(m, close, effort[:, None])
    fingers += first[:, None] * (start[7:] - q[7:])
    wrist = (
        q[:3]
        + phase[:, None] * (close[:3] - q[:3])
        + first[:, None] * (start[:3] - q[:3])
    )
    wr = R.from_rotvec(
        phase[:, None] * (rotation(close[3:7]) * rotation(q[3:7]).inv()).as_rotvec()
    ) * rotation(q[3:7])
    path = rot.apply(wrist - p[0]) + p
    path[:, 2] -= mix([0, 10, 37, 48], [0, 0.003, 0.003, 0])
    path[:30, :2] -= (p[:30, :2] - p[0, :2]) * np.linspace(1, 0, 30)[:, None]
    return start, servo(m, path, rot * wr, fingers)


def servo(m, path, wr, fingers):
    t = np.arange(2201) / 300

    def smooth(x, sigma):
        return CubicSpline(
            np.arange(len(path)) / 30, gaussian_filter1d(x, sigma, axis=0)
        )(t + 0.010)

    p = smooth(path, 1.65)
    r = R.from_rotvec(smooth((wr * wr[0].inv()).as_rotvec(), 1.65)) * wr[0]
    v = np.gradient(p, axis=0) * 300
    w = (r[1:] * r[:-1].inv()).as_rotvec() * 300
    w = np.vstack((w, w[-1]))
    pos = p + 0.208 * v + 0.011 * np.gradient(v, axis=0) * 300
    rr = R.from_rotvec(0.203 * w + 0.0105 * np.gradient(w, axis=0) * 300) * r
    f = smooth(fingers, 1.1)
    f += 0.055 * np.gradient(f, axis=0) * 300
    return np.c_[pos, quat(rr), f.clip(*m.actuator_ctrlrange[-22:].T)]
