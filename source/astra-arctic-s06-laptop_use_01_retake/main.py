"""Run the precomputed dual-hand trajectory over the benchmark socket."""

import argparse
import hashlib
import socket
from pathlib import Path

import numpy as np
from h2r_io.client import receive, send, start_request
from scipy.spatial.transform import Rotation as R


class Tracker:
    def __init__(self, trace):
        self.trace = trace
        self.lag = 0
        self.shift = np.zeros(3)

    def correct(self, ep, ctrl):
        k = ep["tick"]
        out = ctrl[min(k + 1, len(ctrl) - 1)].copy()
        if k < 14 and np.linalg.norm(ep["robot_dq"][:3]) < 1e-7:
            self.lag = k
        if k >= len(self.trace) or k < 24:
            return out
        observed = np.reshape(ep["robot_q"], (2, 29))
        goal = self.trace[k - self.lag, 8:].reshape(2, 29)
        err = goal[:, :3] - observed[:, :3]
        out[:, :3] += 2.4 * np.clip(err, -0.023, 0.023)
        diff = (
            R.from_quat(goal[:, 3:7], scalar_first=True)
            * R.from_quat(observed[:, 3:7], scalar_first=True).inv()
        )
        adjust = R.from_rotvec(1.6 * diff.as_rotvec().clip(-0.18, 0.18))
        out[:, 3:7] = (adjust * R.from_quat(out[:, 3:7], scalar_first=True)).as_quat(
            scalar_first=True
        )
        if 560 < k < 798:
            pose = ep["bodies"]["object_bottom"]
            ref = self.trace[k - 5]
            edge = [0.187, 0.024, 0.044]
            point = pose[:3] + R.from_quat(pose[3:7], scalar_first=True).apply(edge)
            aim = ref[:3] + R.from_quat(ref[3:7], scalar_first=True).apply(edge)
            self.shift = 0.85 * self.shift + 0.15 * (point - aim)
            weight = np.interp(k, [560, 630, 718, 798], [0, 1, 1, 0])
            out[1, :3] += weight * (
                3.5 * self.shift.clip(-0.016, 0.016) + [0, 0.001, -0.009]
            )
            # Flex the thumb toward the lid when the base pitches away.
            pitch = (
                R.from_quat(pose[3:7], scalar_first=True)
                * R.from_quat(ref[3:7], scalar_first=True).inv()
            ).as_rotvec()[0]
            curl = np.interp(k, [630, 665, 702, 740], [0, 1, 1, 0])
            out[1, 9] = np.clip(
                out[1, 9] + curl * np.clip(-2.1 * (pitch + 0.08), 0, 0.24),
                -0.5236,
                1.3963,
            )
        if 829 < k < 995:
            lift = np.interp(k, [829, 870, 925, 960, 995], [0, 1, 1, -0.65, 0])
            out[1, :3] += lift * np.array([0, -0.03, 0.058])
        return out


def named(names, pose):
    return dict(
        zip(
            names,
            [
                value
                for hand in pose
                for value in [hand[:7].tolist(), *hand[7:].tolist()]
            ],
        )
    )


def run(address: str) -> None:
    file = Path(__file__).with_name("tuned.npz")
    with np.load(file) as plan:
        start, ctrl, trace = plan["initial"], plan["ctrl"], plan["trace"]
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(address)
        hello = receive(stream)
        names = hello["joint_names"]
        initial = {ep["episode_id"]: named(names, start) for ep in hello["episodes"]}
        trackers = {key: Tracker(trace) for key in initial}
        send(
            stream,
            start_request(
                hello,
                method="laptop-ik",
                controller={"sha256": hashlib.sha256(file.read_bytes()).hexdigest()},
                initial_robot=initial,
                control_dt_s=hello["dt_s"],
                bodies=["object_bottom"],
            ),
        )
        while not (frames := receive(stream))["done"]:
            commands = {}
            for ep in frames["episodes"]:
                if ep["done"]:
                    continue
                tick = ep["tick"]
                targets = trackers[ep["episode_id"]].correct(ep, ctrl)
                commands[ep["episode_id"]] = {
                    "tick": tick,
                    "joint_targets": named(names, targets),
                }
            send(stream, {"type": "step", "commands": commands})
        print(frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    run(parser.parse_args().socket)
