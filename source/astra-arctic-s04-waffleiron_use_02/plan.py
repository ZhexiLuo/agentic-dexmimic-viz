"""World-space hand IK and inverse dynamics for the Sharpa pair."""

import argparse
from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, RotationSpline

MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
TIPS = np.arange(4, 21, 4)
ROOTS = (8, 37)
HERE = Path(__file__).parent


def keypoints(model, side):
    names = ["hand_C_MC", "thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"]
    for digit in ("index", "middle", "ring", "pinky"):
        names.extend(f"{digit}_{link}" for link in ("PP", "MP", "DP", "fingertip"))
    return np.array([model.body(f"{side}_{name}").id for name in names])


def quat(r):
    q = r.as_quat(scalar_first=True)
    return q * np.where(q[..., :1] < 0, -1, 1)


def fit(model, side, points, root):
    data = mj.MjData(model)
    ids = keypoints(model, side)
    offset = int(model.joint(side + "_wrist_joint").dofadr[0])
    limits = model.jnt_range[model.joint(side + "_wrist_joint").id + 1 :][:22].T
    q = data.qpos[root : root + 29]
    jac = np.empty((21, 3, model.nv))
    vel = np.zeros(model.nv)
    weight = np.ones((21, 1))
    weight[TIPS] = 2.2
    weight[0] = 0.8
    diag = np.r_[[0.21] * 3, [0.03] * 3, [0.012] * 22] ** 2
    path = []
    palm = [0, 5, 9, 13, 17]
    for frame, goal in enumerate(points):
        mj.mj_kinematics(model, data)
        palm_pos = points[frame - 1, palm] if frame else data.xpos[ids[palm]]
        a, b = goal[palm] - goal[0], palm_pos - palm_pos[0]
        rot = Rotation.align_vectors(a, b)[0]
        q[:3] = goal[0] + rot.apply(q[:3] - palm_pos[0])
        q[3:7] = quat(rot * Rotation.from_quat(q[3:7], scalar_first=True))
        previous = q[7:].copy()
        for _ in range(24 if frame == 0 else 5):
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            for j, body in zip(jac, ids):
                mj.mj_jacBody(model, data, j, None, body)
            mat = (jac[:, :, offset : offset + 28] * weight[:, :, None]).reshape(-1, 28)
            rhs = mat.T @ ((goal - data.xpos[ids]) * weight).ravel()
            rhs[6:] -= 0.000065 * (q[7:] - previous) + 0.000008 * q[7:]
            h = mat.T @ mat + np.diag(diag)
            step = np.linalg.solve(h, rhs)
            locked = np.zeros(28, bool)
            for _ in range(5):
                clipped = (q[7:] + step[6:]).clip(*limits) - q[7:]
                locked[6:] |= np.abs(step[6:] - clipped) > 1e-9
                if not locked.any():
                    break
                step[6:] = clipped
                free = ~locked
                step[free] = np.linalg.solve(
                    h[free][:, free], rhs[free] - h[free][:, locked] @ step[locked]
                )
                if np.allclose(step[6:], (q[7:] + step[6:]).clip(*limits) - q[7:]):
                    break
            vel[offset : offset + 28] = np.clip(step, -0.28, 0.28)
            mj.mj_integratePos(model, data.qpos, vel, 1)
            q[7:] = q[7:].clip(*limits)
        path.append(q.copy())
    return np.array(path)


def resample(path, frames):
    k = np.arange(len(path))
    q = np.empty((len(frames), 29))
    q[:, 3:7] = RotationSpline(k, Rotation.from_quat(path[:, 3:7], scalar_first=True))(
        frames
    ).as_quat(scalar_first=True)
    q[:, :3] = CubicSpline(k, path[:, :3])(frames)
    q[:, 7:] = CubicSpline(k, path[:, 7:])(frames)
    return q


def targets(task, model, path):
    ticks = (len(path) - 1) * 10 + 1
    times = np.arange(ticks) / 10
    pos = np.tile(model.qpos0, (ticks, 1))
    for i, r in enumerate(ROOTS):
        pos[:, r : r + 29] = resample(path[:, i], times)
    dt = task.timestep_s
    vel = np.zeros((ticks, model.nv))
    for v, p1, p2 in zip(vel, pos, pos[1:]):
        mj.mj_differentiatePos(model, v, dt, p1, p2)
    vel = gaussian_filter1d(vel, 4, axis=0)
    acc = np.gradient(vel, dt, axis=0)
    torque = np.empty_like(vel)
    data = mj.MjData(model)
    for k, p in enumerate(pos):
        data.qpos[:], data.qvel[:] = p, vel[k]
        mj.mj_fwdPosition(model, data)
        mj.mj_fwdVelocity(model, data)
        data.qacc[:] = acc[k]
        mj.mj_rne(model, data, 1, torque[k])
        torque[k] += model.dof_armature * acc[k] - data.qfrc_passive
    cmd = pos[:, 8:].copy().reshape(ticks, 2, 29)
    for i, gains in enumerate(task.robot.semantics["pose_servos"].values()):
        v = slice(7 + i * 28, 35 + i * 28)
        kp, kd, kr, dr = [
            gains[key]
            for key in (
                "kp_translation",
                "kd_translation",
                "kp_rotation",
                "kd_rotation",
            )
        ]
        load = torque[:, v]
        speed = vel[:, v]
        cmd[:, i, :3] += (load[:, :3] + kd * speed[:, :3]) / kp
        rotation = Rotation.from_quat(cmd[:, i, 3:7], scalar_first=True)
        lead = (load[:, 3:6] + dr * speed[:, 3:6]) / kr
        cmd[:, i, 3:7] = quat(rotation * Rotation.from_rotvec(lead))
        a = slice(22 * i, 22 * (i + 1))
        cmd[:, i, 7:] += (
            load[:, 6:] - model.actuator_biasprm[a, 2] * speed[:, 6:]
        ) / model.actuator_gainprm[a, 0]
    return pos[:, 8:].reshape(ticks, 2, 29), cmd


def build(task, hook=True):
    model = mj.MjModel.from_xml_path(str(task.scene_xml))
    paths = []
    for side, root in zip(task.hand_sides, ROOTS):
        points = task.demo.hands[side].joints_m[:, MANO]
        if hook and side == "right":
            p, q = task.demo.part_pose("top")
            rot = Rotation.from_quat(q, scalar_first=True)
            f = np.arange(len(p))
            blend = np.interp(f, [84, 89, 149, 155], [0, 1, 1, 0])
            edge = np.column_stack(
                [
                    np.interp(f, [89, 93, 99, 108], [0.221, 0.218, 0.196, 0.185]),
                    np.interp(f, [89, 93, 99, 108], [0.002, 0.036, 0.038, 0.031]),
                    np.full(len(p), 0.051),
                ]
            )
            points[:, 4] += blend[:, None] * (p + rot.apply(edge) - points[:, 4])
            points[:, 3] += blend[:, None] * (
                p + rot.apply(edge + [0.024, -0.01, 0.014]) - points[:, 3]
            )
            points[:, 8:21:4] += (
                blend[:, None, None] * rot.apply([0.006, -0.006, 0])[:, None]
            )
        path = fit(model, side, points, root)
        path[:, 3:7] *= np.cumprod(
            np.r_[1, np.sign((path[1:, 3:7] * path[:-1, 3:7]).sum(1))]
        )[:, None]
        path = gaussian_filter1d(path, 1.0, axis=0)
        path[:, 3:7] /= np.linalg.norm(path[:, 3:7], axis=1, keepdims=True)
        paths.append(path)
    return targets(task, model, np.stack(paths, axis=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    ref, cmd = build(h2r_io.load_task(args.task), not args.baseline)
    np.savez(HERE / ("plain.npz" if args.baseline else "plan.npz"), ref=ref, cmd=cmd)
