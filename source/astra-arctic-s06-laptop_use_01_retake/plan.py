"""Offline bimanual kinematics and servo inversion for the Sharpa Wave."""

import argparse
from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
POINTS = np.array(
    [4, 6, 8, 9, 11, 13, 14, 15, 17, 19, 20, 21, 23, 25, 26, 27, 29, 32, 33, 34, 36]
)
DT = 1 / 300


def fit_hand(model, target: np.ndarray, side: int) -> np.ndarray:
    data = mj.MjData(model)
    bodies = POINTS + side * 34
    q = 8 + 29 * side
    v = 7 + 28 * side
    low, high = model.actuator_ctrlrange[22 * side : 22 * (side + 1)].T
    joints = data.qpos[q + 7 : q + 29]
    mj.mj_kinematics(model, data)
    neutral = data.xpos[bodies] - data.xpos[bodies[0]]
    match = [1, 5, 9, 13, 17]
    rot = R.align_vectors(target[0, match] - target[0, 0], neutral[match])[0]
    data.qpos[q : q + 3] = target[0, 0]
    data.qpos[q + 3 : q + 7] = rot.as_quat(scalar_first=True)
    weights = np.ones((21, 1))
    weights[4::4] = 2.6
    jac = np.empty((21, 3, model.nv))
    delta = np.zeros(model.nv)
    plan = []
    for i, t in enumerate(target):
        if i:
            data.qpos[q : q + 3] += t[0] - target[i - 1, 0]
        prev = joints.copy()
        for _ in range(20 if i == 0 else 6):
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            for b, j in zip(bodies, jac):
                mj.mj_jacBody(model, data, j, None, b)
            a = jac.reshape(63, -1)[:, v : v + 28] * weights.repeat(3, axis=0)
            error = ((t - data.xpos[bodies]) * weights).ravel()
            h = a.T @ a + np.diag([0.04] * 3 + [0.001] * 3 + [0.0008] * 22)
            rhs = a.T @ error
            rhs[6:] += 0.0005 * (prev - joints) - 0.000065 * joints
            step = np.linalg.solve(h, rhs)
            bound = ((joints <= low + 1e-7) & (step[6:] < 0)) | (
                (joints >= high - 1e-7) & (step[6:] > 0)
            )
            h[np.where(bound)[0] + 6, np.where(bound)[0] + 6] += 10
            delta[v : v + 28] = np.linalg.solve(h, rhs).clip(-0.25, 0.25)
            mj.mj_integratePos(model, data.qpos, delta, 1.0)
            joints[:] = joints.clip(low, high)
        plan.append(data.qpos[q : q + 29].copy())
    return np.array(plan)


def resample(path: np.ndarray) -> np.ndarray:
    path[:, 3:7] *= np.cumprod(
        np.r_[1, np.sign((path[1:, 3:7] * path[:-1, 3:7]).sum(1))]
    )[:, None]
    path = gaussian_filter1d(path, 0.73, axis=0, mode="nearest")
    out = CubicSpline(np.arange(len(path)), path)(
        np.arange(10 * (len(path) - 1) + 1) / 10
    )
    out[:, 3:7] /= np.linalg.norm(out[:, 3:7], axis=1, keepdims=True)
    return out


def inverse_servo(model, task, path: np.ndarray) -> np.ndarray:
    data = mj.MjData(model)
    full = np.tile(model.qpos0, (len(path), 1))
    full[:, 8:] = path.reshape(len(path), -1)
    vel = np.zeros((len(path), model.nv))
    for k in range(1, len(path)):
        mj.mj_differentiatePos(model, vel[k], DT, full[k - 1], full[k])
    accel = np.diff(vel, axis=0, append=vel[-1:]) / DT
    force = np.empty_like(vel)
    for k in range(len(full)):
        data.qpos[:] = full[k]
        data.qvel[:] = vel[k]
        data.qacc[:] = accel[k]
        mj.mj_fwdPosition(model, data)
        mj.mj_fwdVelocity(model, data)
        mj.mj_rne(model, data, 1, force[k])
        force[k] += model.dof_armature * accel[k] - data.qfrc_passive
    ctrl = path.copy()
    for s, gain in enumerate(task.robot.semantics["pose_servos"].values()):
        j = slice(22 * s, 22 * (s + 1))
        v = 7 + 28 * s
        f = force[:, v : v + 28]
        speed = vel[:, v : v + 28]
        ctrl[:, s, :3] += (f[:, :3] + gain["kd_translation"] * speed[:, :3]) / gain[
            "kp_translation"
        ]
        rv = (f[:, 3:6] + gain["kd_rotation"] * speed[:, 3:6]) / gain["kp_rotation"]
        rv /= np.maximum(1, np.linalg.norm(rv, axis=1, keepdims=True) / 2.95)
        rot = R.from_quat(path[:, s, 3:7], scalar_first=True)
        ctrl[:, s, 3:7] = (rot * R.from_rotvec(rv)).as_quat(scalar_first=True)
        torque = f[:, 6:] - model.actuator_biasprm[j, 2] * speed[:, 6:]
        torque += model.dof_frictionloss[v + 6 : v + 28] * np.tanh(speed[:, 6:] * 6)
        ctrl[:, s, 7:] += torque / model.actuator_gainprm[j, 0]
        ctrl[:, s, 7:] = ctrl[:, s, 7:].clip(*model.actuator_ctrlrange[j].T)
    return ctrl


def build(task_dir: Path) -> None:
    task = h2r_io.load_task(task_dir)
    model = mj.MjModel.from_xml_path(str(task_dir / "scene.xml"))
    hands = []
    for s, side in enumerate(("left", "right")):
        target = task.demo.hands[side].joints_m[:, MANO].astype(float)
        hand = resample(fit_hand(model, target, s))
        hand[:, 7:] = hand[:, 7:].clip(
            *model.actuator_ctrlrange[s * 22 : s * 22 + 22].T
        )
        hands.append(hand)
    path = np.stack(hands, axis=1)
    ctrl = inverse_servo(model, task, path)
    np.savez(Path(__file__).with_name("plan.npz"), path=path, ctrl=ctrl)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    build(parser.parse_args().task)
