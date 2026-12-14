"""Track the wrist and finger splines at the simulator rate."""

import argparse
import hashlib
import socket
from pathlib import Path

import numpy as np
from h2r_io.client import send, receive
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import RotationSpline

from plan import rotation, quat, Rotation, HANDLE


def targets(names, x):
    controls = {}
    for i, hand in enumerate(x):
        controls[names[23 * i]] = hand[:7].tolist()
        controls.update(zip(names[23 * i + 1 : 23 * i + 23], hand[7:].tolist()))
    return controls


def curves(plan, dt):
    ts = np.arange(len(plan)) / 30
    t = np.arange(round(ts[-1] / dt) + 1) * dt
    values = []
    for x in plan.transpose(1, 0, 2):
        s = CubicSpline(ts, x)
        r = RotationSpline(ts, rotation(x[:, 3:7]))
        y = s(t)
        y[:, 3:7] = quat(r(t))
        ff = s(t, 1) * 0.045 + s(t, 2) * 0.0008
        ff[:, :3] = 0.208 * s(t, 1)[:, :3] + 0.0108 * s(t, 2)[:, :3]
        ff[:, 3:6] = 0.203 * r(t, 1) + 0.0104 * r(t, 2)
        vel = s(t, 1)
        vel[:, 3:6] = r(t, 1)
        values.append((y, ff, vel))
    return np.stack(values, axis=2)


def adjustment(frame, handle, memory):
    tick = frame["tick"]
    key = frame["episode_id"]
    correction = memory.setdefault(key, np.zeros(3))
    if 705 <= tick <= 3550:
        sample = min(tick // 10, len(handle) - 1)
        observed = rotation(frame["bodies"]["object_target"][3:7]) * HANDLE
        target = rotation(handle[sample, 3:])
        err = (observed.inv() * target).as_rotvec()
        gain = 0.019
        correction += gain * (np.clip(err, -0.38, 0.38) - 0.42 * correction)
        correction[:] = np.clip(correction, -0.20, 0.20)
    return correction * np.interp(
        tick,
        [705, 835, 1400, 1800, 3050, 3410, 3570],
        [0, 0.50, 0.42, 0.58, 0.58, 0.42, 0],
    )


def control(frame, curves, limits, lag, handle, memory):
    tick = frame["tick"]
    key = frame["episode_id"]
    if key not in lag and any(frame["robot_dq"][:6]):
        lag[key] = max(0, tick - 1)
    delayed, _, speed = curves[:, max(0, tick - lag.get(key, tick))]
    ref, ff, _ = curves[:, min(tick + 1, curves.shape[1] - 1)]
    state = np.reshape(frame["robot_q"], (2, 29))
    vel = np.reshape(frame["robot_dq"], (2, 28))
    change = adjustment(frame, handle, memory)
    root = handle[tick // 10]
    axes = rotation(root[3:])
    adjust = axes * Rotation.from_rotvec(change) * axes.inv()
    pivot = root[:3]
    offset = adjust.apply(ref[0, :3] - pivot) - (ref[0, :3] - pivot)
    cmd = ref + ff
    cmd[0, :3] += 11 * offset
    cmd[:, :3] += 10 * (delayed[:, :3] - state[:, :3]) + 0.24 * (
        speed[:, :3] - vel[:, :3]
    )
    r = rotation(ref[:, 3:7])
    delta = (rotation(state[:, 3:7]).inv() * rotation(delayed[:, 3:7])).as_rotvec()
    delta[0] += r[0].inv().apply(adjust.as_rotvec()) * 1.14
    extra = ff[:, 3:6] + 7 * delta + 0.17 * (speed[:, 3:6] - vel[:, 3:6])
    extra *= np.minimum(1, 3.05 / (1e-9 + np.linalg.norm(extra, axis=1, keepdims=True)))
    cmd[:, 3:7] = quat(r * Rotation.from_rotvec(extra))
    cmd[:, 7:] = np.clip(cmd[:, 7:], *limits)
    return cmd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    path = Path(__file__).with_name("plan.npy")
    plan = np.load(path)
    handle = np.load(path.with_name("handle.npy"))
    memory = {}
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        limits = np.array(hello["ctrl_range"][1:23]).T
        dt = hello["dt_s"]
        traj = curves(plan, dt)
        initial = targets(names, plan[0])
        send(
            stream,
            dict(
                type="start",
                task_id=hello["task_id"],
                binding=dict(
                    method="handle",
                    robot_id=hello["robot_id"],
                    demo_id=hello["demo_id"],
                    controller=dict(
                        plan_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        handle_sha256=hashlib.sha256(
                            path.with_name("handle.npy").read_bytes()
                        ).hexdigest(),
                    ),
                ),
                requirements=dict(
                    bodies=["object_target"], contacts=False, control_dt_s=dt
                ),
                initial_robot={ep["episode_id"]: initial for ep in hello["episodes"]},
            ),
        )
        lag = {}
        while True:
            frames = receive(stream)
            if frames["done"]:
                print(
                    [
                        (f["seed"], f["tick"], f["reason"], f.get("detail"))
                        for f in frames["episodes"]
                    ]
                )
                break
            commands = {
                f["episode_id"]: dict(
                    tick=f["tick"],
                    joint_targets=targets(
                        names, control(f, traj, limits, lag, handle, memory)
                    ),
                )
                for f in frames["episodes"]
                if not f["done"]
            }
            send(stream, dict(type="step", commands=commands))


if __name__ == "__main__":
    main()
