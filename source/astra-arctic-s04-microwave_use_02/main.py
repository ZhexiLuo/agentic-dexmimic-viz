"""Two-hand pose tracking over the h2r evaluation socket."""
import argparse
import hashlib
import socket
from pathlib import Path

import numpy as np
from h2r_io.client import receive, send, start_request
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


def trajectory(plan):
    n = len(plan)
    time = np.arange((n - 1) * 10 + 1) / 300
    frames = np.arange(n) / 30
    q = CubicSpline(frames, plan)(time)
    q[:, :, 3:7] /= np.linalg.norm(q[:, :, 3:7], axis=2, keepdims=True)
    v = np.gradient(q, axis=0) * 300
    u = q.copy()
    for i in range(2):
        rot = Rotation.from_quat(q[:, i, 3:7], scalar_first=True)
        w = (rot[:-1].inv() * rot[1:]).as_rotvec() * 300
        w = np.vstack([w, w[-1]])
        vel = np.column_stack((v[:, i, :3], w))
        acc = gaussian_filter1d(np.gradient(vel, axis=0) * 300, 7, axis=0)
        offset = vel * 0.208 + acc * 0.0107
        u[:, i, :3] += offset[:, :3]
        u[:, i, 3:7] = (rot * Rotation.from_rotvec(offset[:, 3:])).as_quat(scalar_first=True)
    u[:, :, 7:] += 0.041 * v[:, :, 7:]
    weight = np.interp(np.arange(n), [418, 425, 712, 723], [0, 24, 24, 0])
    load = gaussian_filter1d(weight, 1.25)[np.arange(len(u)) // 10]
    u[:, :, 2] += load[:, None] * np.array([0.38, 0.62]) / 300
    return q, v, u


def named(names, poses):
    values = []
    for q in poses.tolist():
        values.append(q[:7])
        values.extend(q[7:])
    return dict(zip(names, values))


def track(frame, trajectory, limits):
    q, v, u = trajectory
    tick = frame["tick"]
    t = max(0, tick - 5)
    command = u[min(tick + 3, len(u) - 1)].copy()
    state = np.reshape(frame["robot_q"], (2, 29))
    speed = np.reshape(frame["robot_dq"], (2, 28))
    command[:, :3] += 3.0 * (q[t, :, :3] - state[:, :3]) + 0.09 * (v[t, :, :3] - speed[:, :3])
    command[:, 7:] = np.clip(command[:, 7:], *limits)
    return command


def balance(frame, hinge, target, tilt):
    i = frame["tick"] // 10
    if 452 < i < 688:
        error = hinge[i + 7] - frame["object_q"][0] - .24 * frame["object_dq"][0]
        tilt += .055 * (np.clip(.62 * error, -.8, .8) - tilt)
        load = tilt * min(1, (i - 452) / 15, (688 - i) / 15)
        target[:, 2] += load * np.array([-.155, .10])
    return tilt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    path = Path(__file__).with_name("plan.npy")
    plan = np.load(path)
    traj = trajectory(plan[:, :-1].reshape(-1, 2, 29))
    hinge = plan[:, -1]
    controller = {"plan_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        limits = np.array([r for r, c in zip(hello["ctrl_range"], hello["joint_controls"])
                           if c == "position"]).reshape(2, 22, 2).transpose(2, 0, 1)
        pose = named(names, traj[0][0])
        tilt = {e["episode_id"]: 0.0 for e in hello["episodes"]}
        send(stream, start_request(hello, method="bimanual-ik", controller=controller,
                                   initial_robot={e["episode_id"]: pose for e in hello["episodes"]},
                                   control_dt_s=2 * hello["dt_s"]))
        while not (frames := receive(stream))["done"]:
            commands = {}
            for frame in frames["episodes"]:
                if frame["done"]:
                    continue
                episode = frame["episode_id"]
                target = track(frame, traj, limits)
                tilt[episode] = balance(frame, hinge, target, tilt[episode])
                commands[episode] = {"tick": frame["tick"], "joint_targets": named(names, target)}
            send(stream, {"type": "step", "commands": commands})
        print(frames)


if __name__ == "__main__":
    main()
