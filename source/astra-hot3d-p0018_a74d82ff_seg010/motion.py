import mujoco as mj
import numpy as np
from grasp import configuration, solve
from kinematics import ORDER, TIPS, Hand, matrix, quat, transform
from plan import derivative, log, mix, ramp, rot, sample, smooth
from scipy.interpolate import CubicSpline

SPAN = [(0, 0, 56, 63), (42, 53, 82, 88), (69, 79, 104, 111), (89, 99, 170, 171)]
TIMES = [
    (4.7838, 12.1238, 54, 57),
    (50, 54, 80, 84),
    (77, 81, 102, 105),
    (96, 101, 170, 172),
]

# Angle, finger and thumb offsets, radius, pad depth, load, thumb ratio, axial offset.
PARAMS = [
    (-0.5242, 10.2747, -2.3047, 18.7339, 0.5763, 12.1234, 1.5079, 7.2433),
    (0.504, 0.116, 3.229, 19.415, 0.264, 11.421, 0.838, 3.24),
    (-0.114, 1.439, -2.562, 16.48, 0.288, 9.572, 0.788, -6.058),
    (0.102, 3.829, 2.599, 18.656, 0.456, 12.496, 1.183, 5.897),
]


def profile(index, hand, config, t, obj):
    g, u, opening = config
    a, b, c, d = SPAN[index]
    blend = ramp(t, a, b) if a else np.ones(len(t))
    blend *= 1 - ramp(t, c, d)
    a, b, c, d = TIMES[index]
    close = ramp(t, a, b) * (1 - ramp(t, c, d))
    r = matrix(obj[:, 3:7])
    grip = transform(obj[:, :3], r, g)
    if index == 0:
        approach = 1 - ramp(t, 0, 7)
        grip[:, :3] += (r @ np.array([-0.032, -0.026, 0.0])) * approach[:, None]
        grip[:, 7:] -= approach[:, None] * opening
    else:
        grip[:, 7:] -= (1 - close)[:, None] * opening * 1.5
    grip[:, 7:] = np.clip(grip[:, 7:], hand.lo, hand.hi)
    return grip, blend, close, close[:, None] * u


def velocity(q):
    r = matrix(q[:, 3:7])
    omega = log(r[:-1].transpose(0, 2, 1) @ r[1:]) * 300
    return np.c_[
        derivative(q[:, :3]), np.vstack([omega[0], omega]), derivative(q[:, 7:])
    ]


def command(model, path, drive, obj, load, side):
    tgt = path.copy()
    r = matrix(path[:, 3:7])
    v = velocity(path)
    a = smooth(derivative(v), 2.0)
    root = model.body(side + "_wrist_carriage")
    mass = root.subtreemass[0]
    # Lumped wrist dynamics with the object load shared during handoffs.
    com = path[:, :3] + r @ np.array([0.007, 0, 0.020])
    obj_com = obj[:, :3] + matrix(obj[:, 3:7]) @ model.body(1).ipos
    ext = (
        (smooth(derivative(derivative(obj_com)), 3.0) - model.opt.gravity)
        * model.body_mass[1]
        * load[:, None]
    )
    f = mass * smooth(derivative(derivative(com)), 2.0) + ext
    torque = np.cross(com - path[:, :3], f - ext) + np.cross(obj_com - path[:, :3], ext)
    local = (r.transpose(0, 2, 1) @ torque[..., None])[..., 0]
    tgt[:, :3] += (f + 62.42 * v[:, :3]) / 300
    rv = (0.207 * a[:, 3:6] + 4.066 * v[:, 3:6] + local) / 20.0
    tgt[:, 3:7] = quat(r @ rot(rv))
    tgt[:, 7:] += (
        drive
        + (
            a[:, 6:] * model.dof_armature[12:34]
            - model.actuator_biasprm[:22, 2] * v[:, 6:]
        )
        / model.actuator_gainprm[:22, 0]
    )
    return tgt, v


def free_motion(hand, human, t):
    path = []
    for j in human:
        path.append(hand.ik(j, path[-1] if path else None))
    return sample(np.array(path), t, 1.5)


def prepare(task, m):
    p, qr = task.demo.part_pose("target")
    r = matrix(qr)
    t = np.arange(10 * (len(p) - 1) + 1) / 10
    obj = sample(np.c_[p, qr], t, 1.45)
    hands = [Hand(m, s) for s in task.hand_sides]
    human = np.stack(
        [task.demo.hands[s].joints_m[:, ORDER] for s in task.hand_sides], axis=1
    )
    local = (human - p[:, None, None]) @ r[:, None]
    free = np.stack(
        [free_motion(h, human[:, j], t) for j, h in enumerate(hands)], axis=1
    )
    return hands, local, free, t, obj


def clearance(index, t):
    if index == 0:
        bump = ramp(t, 53, 58) * (1 - ramp(t, 59, 63))
        normal = np.array([-0.50, 0, 0.866])
        shift = normal[None] * np.array([-0.019, 0.013, 0.008, 0.008, 0.008])[:, None]
        shift[2:] += np.array(
            [[-0.018, 0.004, 0.007], [-0.024, 0.005, 0.008], [-0.022, 0.001, 0.001]]
        )
    if index == 1:
        bump = ramp(t, 40, 46) * (1 - ramp(t, 47, 52)) + ramp(t, 81, 85) * (
            1 - ramp(t, 86, 89)
        )
        shift = np.array(
            [[-0.026, 0, 0], [0.001, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]
        )
    if index == 2:
        bump = ramp(t, 101, 105) * (1 - ramp(t, 107, 111))
        shift = np.array(
            [[-0.019, 0.018, 0], [0.01, 0.008, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]
        )
    if index == 3:
        bump = ramp(t, 89, 94) * (1 - ramp(t, 95, 99))
        shift = np.array(
            [[0.014, 0, 0], [-0.006, -0.008, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]
        )
    return bump, shift


def spread(h, path, rotations, t, index):
    bump, shift = clearance(index, t)
    change = np.zeros((168, 22))
    for k in np.flatnonzero(bump[::10] > 0):
        q = path[k * 10].copy()
        target = h.fk(q)[TIPS] + (shift @ rotations[k * 10].T) * bump[k * 10]
        for _ in range(8):
            x = h.fk(q)[TIPS]
            jac = np.vstack([h.derivative(b, p) for b, p in zip(h.ids[TIPS], x)])
            jac[:, :6] = 0
            delta = solve(jac, (target - x).ravel(), q[7:], h)
            q = h.advance(q, delta)
        change[k] = q[7:] - path[k * 10, 7:]
    path[:, 7:] += CubicSpline(np.arange(168), smooth(change, 0.63))(t)


def assemble(data, configs):
    hands, _local, free, t, obj = data
    path = free.copy()
    drive = np.zeros_like(path[:, :, 7:])
    loads = np.zeros(path.shape[:2])
    for i, config in enumerate(configs):
        j = 1 - i % 2
        grip, blend, close, force = profile(i, hands[j], config, t, obj)
        path[:, j] = mix(path[:, j], grip, blend)
        drive[:, j] += force
        loads[:, j] += close
    loads /= np.maximum(1.0, loads.sum(1, keepdims=True))
    targets = np.empty_like(path)
    vel = np.zeros((len(t), 62))
    for j, h in enumerate(hands):
        for i in [1, 3] if j == 0 else [0, 2]:
            spread(h, path[:, j], matrix(obj[:, 3:7]), t, i)
        if j == 0:
            late = ramp(t, 90, 94.5) * (1 - ramp(t, 95.5, 99.8))
            path[:, j, :3] += late[:, None] * (
                matrix(obj[:, 3:7]) @ np.array([0.002, 0.003, 0.011])
            )
        path[:, j, 7:] = np.clip(path[:, j, 7:], h.lo, h.hi)
        targets[:, j], vel[:, h.v] = command(
            h.m, path[:, j], drive[:, j], obj, loads[:, j], h.side
        )
    return np.c_[obj, path.reshape(len(t), -1)], vel, targets


def plan(task) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model = mj.MjModel.from_xml_path(str(task.scene_xml))
    data = prepare(task, model)
    hands, local = data[:2]
    configs = [
        configuration(i, x, hands[1 - i % 2], local[:, 1 - i % 2])
        for i, x in enumerate(PARAMS)
    ]
    return assemble(data, configs)
