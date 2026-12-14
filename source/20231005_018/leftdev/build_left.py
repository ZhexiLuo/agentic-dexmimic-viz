"""Build the left Sharpa Wave plan for TACO seq_20231005_018."""

import argparse
from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
# Left wrist and thumb-to-pinky body IDs in this task's fixed scene.
BODIES = [4, 6, 8, 9, 11, 13, 14, 15, 17, 19, 20, 21, 23, 25, 26, 27, 29, 32, 33, 34, 36]
WEIGHTS = np.full((21, 1), 0.5)
WEIGHTS[4::4] = 1.5
PALM = Rotation.from_matrix(np.diag([1, -1, -1]))


class HandleIK:
    def __init__(self, task: Path):
        case = h2r_io.load_task(task)
        self.model = mj.MjModel.from_xml_path(str(case.scene_xml))
        self.data = mj.MjData(self.model)
        self.data.qpos[:14] = np.hstack(list(case.initial_object_state["object_roots"].values()))
        self.data.qpos[43:46] = [0.7, 0, 1]
        self.low, self.high = self.model.actuator_ctrlrange[:22].T
        self.origin, quaternion = case.demo.part_pose("target")
        rotation = Rotation.from_quat(np.roll(quaternion, -1, axis=1))
        # Align the handle with local -Y. Solve translations in millimeters.
        self.frame = rotation * rotation[0].inv() * Rotation.from_euler("z", -28, degrees=True)
        joints = case.demo.hands["left"].joints_m
        local = (joints - self.origin[:, None]) @ self.frame.as_matrix()
        self.target = local[:, MANO] * 1000

    def pose(self, x: np.ndarray, i: int = 0) -> np.ndarray:
        position = self.frame[i].apply(x[:3] / 1000) + self.origin[i]
        rotation = self.frame[i] * Rotation.from_rotvec(x[3:6]) * PALM
        return np.r_[position, np.roll(rotation.as_quat(), 1), x[6:]]

    def jacobian(self, point: np.ndarray, body: int) -> np.ndarray:
        jac = np.zeros((3, self.model.nv))
        mj.mj_jac(self.model, self.data, jac, None, point, body)
        return jac[:, 12:40]

    def objective(self, y, start, goal, touch, reg, penalty) -> tuple[float, np.ndarray]:
        m, data = self.model, self.data
        x = y.copy()
        x[:3] *= 100
        data.qpos[14:43] = self.pose(x)
        mj.mj_fwdPosition(m, data)
        axes = self.frame[0].as_matrix()
        errors = ((data.xpos[BODIES] - self.origin[0]) @ axes * 1000 - goal) * WEIGHTS
        cost = np.sum(errors**2) * 0.5
        grad = np.zeros(28)
        for body, error in zip(BODIES, errors * WEIGHTS):
            grad += (axes @ error) @ self.jacobian(data.xpos[body], body) * 1000

        for c in data.contact:
            i, h = c.geom
            if min(i, h) >= 90 or max(i, h) < 37:
                continue
            depth = c.dist * 1000
            cost += 0.5 * penalty * depth**2
            relative = self.jacobian(c.pos, m.geom_bodyid[h]) - self.jacobian(c.pos, m.geom_bodyid[i])
            grad += penalty * depth * 1000 * c.frame[:3] @ relative
        # The handle is collision geom 12. Penalize separation at the grasp only.
        for geom, weight in touch:
            ends = np.zeros(6)
            distance = mj.mj_geomDistance(m, data, geom, 12, 1.0, ends)
            normal = (ends[3:] - ends[:3]) / distance
            finger = self.jacobian(ends[:3], m.geom_bodyid[geom])
            cost += 0.5 * weight * (1000 * distance) ** 2
            grad += weight * distance * 1e6 * normal @ (-finger)

        grad[:3] = grad[:3] @ axes * 0.1
        rotation = Rotation.from_rotvec(x[3:6]) * PALM
        perturbed = Rotation.from_rotvec(x[3:6] + np.eye(3) * 1e-6) * PALM
        grad[3:6] = grad[3:6] @ ((rotation.inv() * perturbed).as_rotvec() / 1e-6).T
        delta = y - start
        return cost + 0.5 * reg**2 * (delta @ delta), grad + reg**2 * delta

    def solve(self, start, goal, touch=(), reg=13.0, penalty=150, iterations=55) -> np.ndarray:
        y = start.copy()
        y[:3] /= 100.0
        result = minimize(
            self.objective, y, jac=True, method="L-BFGS-B",
            args=(y, goal, touch, reg, penalty),
            bounds=[(None, None)] * 6 + list(zip(self.low, self.high)),
            options={"maxiter": iterations, "maxcor": 30, "ftol": 1e-8},
        )
        result.x[:3] *= 100
        return result.x

    def reach_and_release(self) -> np.ndarray:
        finger = [0.9, 0, 1.3, 1.1]
        start = np.array([-5, -159, 127, 0.32, 0.35, -0.03, 1.45, -0.12, 0.32, -0.1, 0.5,
                          *(finger * 3), 0, *finger])
        # Palm, index, middle, ring and opposing thumb contacts on the handle.
        contacts = [(37, 20), (53, 20), (63, 20), (73, 5), (43, 10)]
        grasp = self.solve(start, self.target[20:80].mean(0), contacts, 3, 50, 300)
        plan = np.tile(grasp, (129, 1))
        for frames in (range(13, -1, -1), range(101, 121)):
            x = grasp.copy()
            for i in frames:
                goal = self.target[i].copy()
                if i > 114:
                    goal[:, 2] = np.maximum(goal[:, 2], -36)
                if i in (7, 106):
                    x[1] -= 6
                self.data.qpos[14:43] = self.pose(x)
                mj.mj_kinematics(self.model, self.data)
                hand = (self.data.xpos[BODIES] - self.origin[0]) @ self.frame[0].as_matrix() * 1000
                x[:3] += 0.8 * (goal[4::4] - hand[4::4]).mean(0)
                x = self.solve(x, goal)
                plan[i] = x
        plan[121:] = plan[120]
        return plan


def wrist_command(wrist: np.ndarray) -> np.ndarray:
    velocity = np.gradient(wrist[:, :3], axis=0)
    rotation = Rotation.from_quat(wrist[:, 3:7], scalar_first=True)
    omega = np.r_[np.zeros((1, 3)), (rotation[1:] * rotation[:-1].inv()).as_rotvec()]
    omega = (np.roll(omega, -1, axis=0) + omega) * 0.5
    omega[-1] = 0

    def lead(v: np.ndarray) -> np.ndarray:
        return 6.2 * v + 9.75 * np.gradient(v, axis=0)

    quat = (Rotation.from_rotvec(lead(omega)) * rotation).as_quat(scalar_first=True)
    quat[1:] *= np.cumprod(np.sign((quat[1:] * quat[:-1]).sum(1)))[:, None]
    return np.c_[wrist[:, :3] + lead(velocity), quat]


def build(task: Path, output: Path) -> None:
    ik = HandleIK(task)
    x = ik.reach_and_release()
    frames = np.arange(len(x))

    def ramp(a: int, b: int) -> np.ndarray:
        t = np.clip((frames - a) / (b - a), 0.0, 1.0)
        return t * t * (3 - 2 * t)

    x[:, :3] += np.array([-10.0, 0, 0]) * np.exp(-((frames - 3) / 2.8) ** 2)[:, None]
    x[:, :3] += np.array([6.0, -4, -6]) * np.exp(-((frames - 24) / 4) ** 2)[:, None]
    # Offset handle sag and wrist compliance during the unsupported interval.
    lift = ramp(14, 25) - ramp(86, 98)
    x[:, :3] += np.c_[-7 * lift, 3 * lift, 23 * lift]
    x[:, 3] += 0.18 * lift
    x[:, 5] += 0.045 * lift
    x = gaussian_filter1d(x, 0.85, axis=0, mode="nearest")
    poses = np.array([ik.pose(pose, i) for i, pose in enumerate(x)])
    grip = ramp(12, 17) - ramp(96, 101)
    squeeze = np.array([
        0.18, 0.04, 0.22, 0, 0.05,
        0.25, 0.08, 0.35, 0.05,
        0.2, 0.05, 0.35, 0.15,
        0.06, 0.04, 0.15, 0.05,
        0, 0.03, 0.03, 0.05, 0.05,
    ])
    fingers = poses[:, 7:] + grip[:, None] * squeeze + 1.33 * np.gradient(poses[:, 7:], axis=0)
    commands = np.c_[wrist_command(poses), np.clip(fingers, ik.low, ik.high)]
    np.savez(output, q=commands, initial=poses[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.task, args.output)
