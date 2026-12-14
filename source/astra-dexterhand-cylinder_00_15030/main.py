"""Physical trajectory controller for the left Sharpa hand."""

import argparse
import hashlib
import socket
from pathlib import Path

import h2r_io
from h2r_io.client import receive, send, start_request
import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation, Slerp

from grasp import grasp, rotation
from fit import fit


def squeeze(task, pose: np.ndarray) -> np.ndarray:
    """Map balanced normal forces to finger servo set points."""
    model = mj.MjModel.from_xml_path(str(task.scene_xml))
    data = mj.MjData(model)
    data.qpos[7:36] = pose
    data.qpos[36:39] = [0.55, 0.3, 1.2]
    mj.mj_forward(model, data)
    contacts = [c for c in data.contact if c.geom1 == 3]
    jac = np.zeros((3, model.nv))
    rows = []
    for contact in contacts:
        mj.mj_jac(model, data, jac, None, contact.pos, model.geom_bodyid[contact.geom2])
        rows.append(contact.frame[:3] @ jac[:, 6:34])
    matrix = np.array(rows).T
    wrench = matrix[:6] / np.array([1, 1, 1, 0.06, 0.06, 0.06])[:, None]
    n = len(rows)
    forces = lsq_linear(
        np.vstack([wrench, 0.12 * np.eye(n)]), np.r_[np.zeros(6), np.full(n, 0.18)], bounds=(0.0, 5.0)
    ).x
    torque = -2.8 * (matrix[6:] @ forces)
    torque += np.tanh(100 * torque) * model.dof_frictionloss[12:34]
    return (pose[7:] + torque / model.actuator_gainprm[:22, 0]).clip(*model.actuator_ctrlrange[:22].T)


def plan(task, pose: np.ndarray, dt: float):
    time = task.demo.time_s
    p, q = fit(task, pose)
    frames = np.arange(round(time[-1] / dt) + 1) * dt
    sigma = 0.048 / dt

    def smooth(x):
        return gaussian_filter1d(x, sigma, axis=0, mode="nearest")

    obj = smooth(np.array([np.interp(frames, time, dim) for dim in p.T]).T)
    rot = Slerp(time, rotation(q))(frames.clip(max=time[-1]))
    rot = rotation(smooth(rot.as_quat(scalar_first=True)))
    relative = rot * rotation(q[0]).inv()
    wr = relative * rotation(pose[3:7])

    def translation(target: np.ndarray) -> np.ndarray:
        # The servo inverse is linear in both center and rotating lever arm.
        velocity = np.gradient(target, dt, axis=0)
        acceleration = np.gradient(velocity, dt, axis=0)
        return target + (62.43 * velocity + 3.4 * acceleration) / 300.0

    omega = (wr[1:] * wr[:-1].inv()).as_rotvec() / dt
    omega = np.vstack([omega, omega[-1]])
    alpha = np.gradient(omega, dt, axis=0)
    feed = translation(obj) + [0.0, 0.0, 1.47 / 300.0]
    spin = (4.07 * omega + 0.207 * alpha) / 20.0
    return (
        feed,
        translation(relative.as_matrix()),
        Rotation.from_rotvec(spin) * relative,
        p[0],
        rotation(q[0]),
    )


class Tracker:
    def __init__(self, path: tuple, pose: np.ndarray, fingers: np.ndarray) -> None:
        self.path = path
        self.offset = np.zeros(3)
        self.bias = Rotation.identity()
        self.pose = pose
        self.fingers = fingers
        self.start = rotation(pose[3:7])

    def step(self, frame: dict) -> np.ndarray:
        feed, arm, rot, p0, r0 = self.path
        i = frame["tick"]
        k = min(i + 3, len(feed) - 1)
        hand = np.array(frame["robot_q"][:7])
        body = np.array(frame["bodies"]["object_cylinder"][:7])
        # Filter relative slip in the initial hand frame, shared by all time steps.
        relative = rotation(hand[3:]) * self.start.inv()
        observed = relative.inv() * rotation(body[3:]) * r0.inv()
        self.bias = Rotation.from_rotvec(0.038 * (observed * self.bias.inv()).as_rotvec()) * self.bias
        delta = relative.inv().apply(hand[:3] - body[:3]) - (self.pose[:3] - p0)
        self.offset += 0.038 * (delta - self.offset)
        pos = feed[k] + arm[k] @ self.bias.inv().apply(self.pose[:3] - p0 + self.offset)
        attitude = rot[k] * self.bias.inv() * self.start
        return np.r_[pos, attitude.as_quat(scalar_first=True), self.fingers]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    pose = grasp(task)
    fingers = squeeze(task, pose)
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        dt = hello["dt_s"]
        path = plan(task, pose, dt)

        def targets(q: np.ndarray) -> dict:
            return dict(
                zip(
                    hello["joint_names"],
                    [q[:7].tolist(), *q[7:].tolist(), [0.55, 0.3, 1.2, 1, 0, 0, 0], *([0.0] * 22)],
                )
            )

        trackers = {e["episode_id"]: Tracker(path, pose, fingers) for e in hello["episodes"]}
        digest = hashlib.sha256(
            b"".join(
                Path(__file__).with_name(name).read_bytes() for name in ["grasp.py", "fit.py", "main.py"]
            )
        ).hexdigest()
        send(
            stream,
            start_request(
                hello,
                method="cylinder",
                controller={"source_sha256": digest},
                initial_robot={k: targets(pose) for k in trackers},
                control_dt_s=2 * dt,
                bodies=["object_cylinder"],
            ),
        )
        while not (frames := receive(stream))["done"]:
            commands = {}
            for f in frames["episodes"]:
                if not f["done"]:
                    key = f["episode_id"]
                    commands[key] = {"tick": f["tick"], "joint_targets": targets(trackers[key].step(f))}
            send(stream, {"type": "step", "commands": commands})
        for f in frames["episodes"]:
            print(f["seed"], f["tick"], f["reason"])


if __name__ == "__main__":
    main()
