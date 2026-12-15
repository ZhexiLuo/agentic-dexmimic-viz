import argparse
import hashlib
import socket
from pathlib import Path

import numpy as np
from h2r_io.client import receive, send, start_request
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R


def schedule(plan: np.ndarray) -> np.ndarray:
    time = np.arange(len(plan)) / 30
    ticks = (np.arange(10 * (len(plan) - 1)) + 1.3) / 300
    # Use a continuous quaternion sign before filtering the wrist path.
    quat = plan[:, 3:7].copy()
    quat[1:] *= np.sign(np.sum(quat[1:] * quat[:-1], axis=1)).cumprod()[:, None]
    smooth = gaussian_filter1d(plan, 1.25, axis=0)
    base = CubicSpline(time, smooth[:, :3])
    xyz = base(ticks) + 0.205 * base(ticks, 1) + 0.0106 * base(ticks, 2)
    rot = R.from_quat(CubicSpline(time, gaussian_filter1d(quat, 1.85, axis=0))(ticks), scalar_first=True)
    w = (rot[1:] * rot[:-1].inv()).as_rotvec() * 300
    w = np.vstack([w, w[-1]])
    lead = 0.202 * w + 0.0101 * np.gradient(w, 1 / 300, axis=0)
    lead /= np.maximum(1.0, np.linalg.norm(lead, axis=1, keepdims=True) / 2.75)
    target = R.from_rotvec(lead) * rot
    finger = CubicSpline(time, smooth[:, 7:])
    angles = finger(ticks) + 0.043 * finger(ticks, 1)
    return np.column_stack([xyz, target.as_quat(scalar_first=True), angles])


def named(names: list[str], pose: np.ndarray) -> dict:
    values = []
    for hand in pose:
        values.append(hand[:7].tolist())
        values.extend(hand[7:].tolist())
    return dict(zip(names, values, strict=True))


def correct(target: np.ndarray, base: np.ndarray, observed: np.ndarray, frame: float) -> None:
    actual = R.from_quat(observed[3:7], scalar_first=True)
    rotation = R.from_quat(base[3:], scalar_first=True)
    difference = actual * rotation.inv()
    center = np.array([-0.02, 0.14, -0.055])
    delta = observed[:3] - base[:3] + actual.apply(center) - rotation.apply(center)
    if 190 <= frame < 225:
        level = np.interp(frame, [190, 197, 215, 224], [0, 1, 1, 0])
        push = np.clip(145 * difference.as_rotvec()[2] + 3 * observed[12], -15, 15)
        force = level * rotation.apply([-push, 15, 0])
        target[:, :3] -= level * np.clip(delta * 500, -5, 5) / 300
        target[0, :3] += force / 300
        target[1, :3] -= force / 300
    if 228 <= frame < 405:
        weight = np.interp(frame, [228, 237, 391, 404], [0, 1, 1, 0])
        adjust = R.from_rotvec(difference.as_rotvec() * weight)
        pivot = base[:3] + rotation.apply(center)
        target[0, :3] = pivot + delta * weight + adjust.apply(target[0, :3] - pivot)
        target[0, 3:7] = (adjust * R.from_quat(target[0, 3:7], scalar_first=True)).as_quat(scalar_first=True)
    if 401 <= frame < 517:
        target[:, 1] += np.interp(frame, [418, 425, 443, 457, 470, 478], [0, 0.035, 0.04, 0, -0.01, 0])
        target[:, 2] -= np.interp(frame, [401, 410, 502, 517], [0, 0.004, 0.004, 0])
        squeeze = np.interp(frame, [410, 418, 432, 438], [0, 0.029, 0.029, 0])
        target[:, :3] += np.array([[1], [-1]]) * rotation.apply([0, squeeze, 0])
    if 407 <= frame < 714:
        contact = np.interp(np.linalg.norm(delta), [0.06, 0.14], [1, 0])
        pressure = np.interp(frame, [407, 417, 431, 439, 655, 672, 704, 710], [0, 1, 1, 0, 0, 1, 1, 0])
        support = np.interp(frame, [418, 424, 705, 713], [0, 1, 1, 0])
        left = np.interp(
            frame,
            [425, 439, 457, 465, 472, 482, 491, 660, 677],
            [0.42, 0.62, 0.63, 0.94, 0.87, 0.45, 0, 0, 0.55],
        )
        target[:, :3] += contact * np.array([[1], [-1]]) * rotation.apply([0, 0.061 * pressure, 0])
        target[:, 2] += contact * support * 0.088 * np.array([left, 1 - left])
        target[:, :3] -= contact * support * delta.clip(-0.03, 0.03) * 0.7


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    path = Path(__file__).with_name("plan.npy")
    data = np.load(path)
    plan = data[:, :58].reshape(-1, 2, 29)
    base = data[:, 58:]
    commands = np.stack([schedule(hand) for hand in plan.transpose(1, 0, 2)], axis=1)
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        initial = named(names, plan[0])
        send(
            stream,
            start_request(
                hello,
                method="hinge",
                controller={"sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
                initial_robot={e["episode_id"]: initial for e in hello["episodes"]},
                control_dt_s=hello["dt_s"],
                bodies=["object_bottom"],
            ),
        )
        while not (frames := receive(stream))["done"]:
            steps = {}
            for frame in frames["episodes"]:
                if not frame["done"]:
                    tick = frame["tick"]
                    target = commands[tick].copy()
                    if 1900 <= tick < 7140:
                        correct(
                            target,
                            base[round(tick / 10)],
                            np.array(frame["bodies"]["object_bottom"]),
                            tick / 10,
                        )
                    steps[frame["episode_id"]] = {"tick": tick, "joint_targets": named(names, target)}
            send(stream, {"type": "step", "commands": steps})
        for frame in frames["episodes"]:
            print(frame["seed"], frame["tick"], frame["reason"])


if __name__ == "__main__":
    main()
