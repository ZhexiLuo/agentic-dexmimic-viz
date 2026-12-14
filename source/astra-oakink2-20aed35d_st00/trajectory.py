import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

from grasp import PADS, TIPS, Planner


def preload(p: Planner, q: np.ndarray, forces=(2.6, 1.7, 2.2)) -> np.ndarray:
    p.forward(1, q)
    j = np.stack([p.gap_jac(p.nearest(pair))[6:] for pair in PADS])
    # Convert inward contact loads to position-servo deflections.
    tau = -np.array(forces) @ j
    return np.clip(q[7:] + tau / p.kp, *p.limits)


def left_path(p: Planner) -> np.ndarray:
    frames = [0, 10, 18, 23, 26, 29, 32, 35, 38, 41, 45, 50, 58, 68, 110, 160, 220, 280, 313, 320, 324]
    weights = np.ones(21)
    weights[TIPS] = 3.
    q = p.initial(0, p.refs[0][0])
    keys = []
    for i in frames:
        target = p.refs[0][i] + [-.009, -.004, .012]
        q = p.fit(0, q, target, weights, 20 if not keys else 9)
        keys.append(q)
    return CubicSpline(frames, keys, bc_type='clamped')(np.arange(325))


def right_path(p: Planner, q: np.ndarray) -> np.ndarray:
    demo = p.task.demo
    x, r = demo.part_pose(demo.part_order[1])
    path = x + R.from_quat(r, scalar_first=True).apply(p.m.body_ipos[2])
    frame = np.arange(len(x))
    yaw = np.interp(frame, [0, 12, 30, 45, 130, 212, 255, 324], [0, 0, 17, 23, 30, 30, 34, 33])
    rot = R.from_euler('z', gaussian_filter1d(yaw, 3)[:, None], degrees=True)
    bottle = demo.part_pose(demo.part_order[0])[0][0]
    # Center the open rim over the nozzle before the second descent.
    align = np.interp(frame, [0, 228, 237, 250, 275, 324], [0, 0, 1, 1, .6, .6])
    path[:, :2] += align[:, None] * (bottle[:2] + [.003, -.007] - path[:, :2])
    path[50:, 2] = np.maximum(path[50:, 2], .865)
    path[:11] = p.center
    path = gaussian_filter1d(path, 1.7, axis=0)
    pos = path + rot.apply(q[:3] - p.center)
    quat = (rot * R.from_quat(q[3:7], scalar_first=True)).as_quat(scalar_first=True)
    close = np.clip((frame - 1.) / 4., 0., 1.)
    fingers = q[7:] + close[:, None] * (preload(p, q) - q[7:])
    return np.c_[pos, quat, fingers]


def servo(path: np.ndarray, ticks: np.ndarray, gains: dict, mass: float) -> np.ndarray:
    dt = 1 / 30
    ref = CubicSpline(np.arange(len(path)) * dt, path, bc_type='clamped')
    t = np.minimum(ticks + .013, (len(path) - 1) * dt)
    # Invert the translational and rotational spring-dampers along the spline.
    action = ref(t)
    action[:, :3] += (ref(t, 1)[:, :3] * gains['kd_translation'] +
                      mass * ref(t, 2)[:, :3]) / gains['kp_translation']
    rot = R.from_quat(path[:, 3:7], scalar_first=True)
    omega = (rot[:-1].inv() * rot[1:]).as_rotvec() / dt
    rates = CubicSpline((np.arange(len(omega)) + .5) * dt, omega)
    offset = (rates(t) * gains['kd_rotation'] + .2 * rates(t, 1)) / gains['kp_rotation']
    target = R.from_quat(action[:, 3:7], scalar_first=True) * R.from_rotvec(offset)
    action[:, 3:7] = target.as_quat(scalar_first=True)
    return action


def plan(p: Planner) -> tuple:
    q = p.grasp()
    paths = [left_path(p), right_path(p, q)]
    paths[1][0] = q
    initial = np.concatenate([path[0] for path in paths])
    ticks = np.arange(0, 3240, 3) / 300
    commands = []
    for s, path in zip(p.sides, paths):
        gains = p.task.robot.semantics['pose_servos'][s + '_wrist_joint']
        mass = p.m.body_subtreemass[p.m.body(gains['body']).id]
        cmd = servo(path, ticks, gains, mass)
        cmd[:, 7:] = np.clip(cmd[:, 7:], *p.limits)
        commands.append(cmd)
    return initial, np.column_stack(commands)
