"""Joint-target client for DexRetargetBench."""

import argparse
import hashlib
import socket
from pathlib import Path

import mujoco as mj
import numpy as np
from h2r_io.client import receive, send, start_request
from plan import build, rot
from scipy.interpolate import CubicSpline

PERIOD = 3


def pack(names, q):
    values = []
    for hand in q:
        values.append(hand[:7].tolist())
        values.extend(hand[7:].tolist())
    return dict(zip(names, values))


def alignment(frame, reference, hand):
    t = frame["tick"]
    state = frame["bodies"]["object_bottom"]
    pose = rot(state[3:7])
    center = state[:3] + pose.apply(reference[0])
    desired = reference[1][max(0, t - 5)]
    delta = center - desired[:3]
    yaw = (pose * rot(desired[3:]).inv()).as_rotvec()[2]
    shift = delta[None, :] + np.clip(yaw, -0.4, 0.4) * np.cross(
        [0, 0, 1], hand - desired[:3]
    )
    shift[:, 2] = 0
    strength = np.interp(
        t / 10,
        [185, 217, 232, 251, 263, 342, 356, 374, 389, 462, 482, 494, 525, 800, 827],
        [0, 0.6, 0.35, 0.12, 0.48, 0.5, 0.3, 0.1, 0.55, 0.7, 0.76, 0.35, 0.16, 0.16, 0],
    )
    return (
        strength
        * shift
        / np.maximum(1, np.linalg.norm(shift, axis=1, keepdims=True) / 0.072)
    )


def control(frame, data, reference=None):
    t = frame["tick"]
    q, v, f = data
    i = min(t + 4, len(q) - 1)
    j = max(0, t - 5)
    pos = np.reshape(frame["robot_q"], (2, 29))
    vel = np.reshape(frame["robot_dq"], (2, 28))
    goal = q[i].copy()
    goal[:, :3] += (
        f[i, :, :3] + 720 * (q[j, :, :3] - pos[:, :3]) + 32 * (v[j, :, :3] - vel[:, :3])
    ) / 300
    if reference is not None and 1850 < t < 8270:
        goal[:, :3] += 3.4 * alignment(frame, reference, q[j, :, :3])
    goal[:, 7:] += f[i, :, 6:]
    for side in range(2):
        error = np.empty(3)
        mj.mju_subQuat(error, q[j, side, 3:7], pos[side, 3:7])
        torque = f[i, side, 3:6] + 40 * error + 1.8 * (v[j, side, 3:6] - vel[side, 3:6])
        mj.mju_quatIntegrate(goal[side, 3:7], torque, 0.05)
        mj.mju_normalize4(goal[side, 3:7])
    return goal


def run(stream, plan):
    hello = receive(stream)
    names = hello["joint_names"]
    grid = np.arange(hello["end_tick"] + 1)
    samples = [CubicSpline(np.arange(len(x)) * 10, x)(grid) for x in plan[:3]]
    reference = plan[3][0, :3], CubicSpline(np.arange(len(plan[4])) * 10, plan[4])(grid)
    q = samples[0]
    q[:, :, 3:7] /= np.linalg.norm(q[:, :, 3:7], axis=2, keepdims=True)
    initial = {e["episode_id"]: pack(names, q[0]) for e in hello["episodes"]}
    digest = hashlib.sha256(b"".join(x.tobytes() for x in plan)).hexdigest()
    send(
        stream,
        start_request(
            hello,
            method="box-ik",
            controller={"plan_sha256": digest},
            control_dt_s=PERIOD * hello["dt_s"],
            initial_robot=initial,
            bodies=["object_bottom", "object_top"],
        ),
    )
    while True:
        message = receive(stream)
        if message.get("done"):
            print(message)
            return
        commands = {}
        for ep in message["episodes"]:
            if not ep["done"]:
                targets = control(ep, samples, reference)
                commands[ep["episode_id"]] = {
                    "tick": ep["tick"],
                    "joint_targets": pack(names, targets),
                }
        send(stream, {"type": "step", "commands": commands})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    plan = build(args.task)
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        run(stream, plan)


if __name__ == "__main__":
    main()
