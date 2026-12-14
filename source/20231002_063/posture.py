"""Fit free-hand poses to the benchmark's MANO landmarks."""

import argparse
from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

MANO = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]


def landmarks(model: mj.MjModel, side: str) -> list[int]:
    names = [f"{side}_hand_C_MC"]
    for finger in ("thumb", "index", "middle", "ring", "pinky"):
        links = ("MC", "PP", "DP") if finger == "thumb" else ("PP", "MP", "DP")
        names.extend(f"{side}_{finger}_{link}" for link in (*links, "fingertip"))
    return [model.body(name).id for name in names]


def fit_hand(task, side: str) -> np.ndarray:
    model = mj.MjModel.from_xml_path(str(task.scene_xml))
    data = mj.MjData(model)
    ids = landmarks(model, side)
    wrist = model.joint(f"{side}_wrist_joint")
    q, v = wrist.qposadr[0], wrist.dofadr[0]
    bounds = [(None, None)] * 6 + list(model.jnt_range[wrist.id+1:wrist.id+23])
    target = task.demo.hands[side].joints_m[:, MANO]
    path = np.empty((len(target), 29))
    tool_xyz, tool_rot = task.demo.part_pose("tool")
    # Move the inactive hand out of the fitting volume.
    data.qpos[16] = data.qpos[45] = 2.0
    model.geom_margin[model.geom_group == 3] = 0.005
    mj.mj_kinematics(model, data)
    base = [5, 9, 13, 17]
    neutral = data.xpos[ids] - data.xpos[ids[0]]
    rot, _ = Rotation.align_vectors(target[-1, base] - target[-1, 0], neutral[base])
    x = np.r_[10 * target[-1, 0], np.zeros(25)]
    x[2] += 0.7
    if side == "left":
        x[0] -= 0.6
    x[6] = 0.3
    torque = np.zeros(3)
    weights = np.ones((21, 1))
    weights[4::4] = 6
    regularizer = np.r_[np.full(3, 0.001), np.full(3, 0.0008), np.full(22, 0.0001)]

    def objective(z: np.ndarray) -> tuple[float, np.ndarray]:
        r = rot * Rotation.from_rotvec(z[3:6])
        data.qpos[q:q+3] = z[:3] / 10
        data.qpos[q+3:q+7] = r.as_quat(scalar_first=True)
        data.qpos[q+7:q+29] = z[6:]
        mj.mj_fwdPosition(model, data)
        delta = data.xpos[ids] - target[frame]
        grad = np.zeros(model.nv)
        energy = np.sum(weights * delta**2)
        for j, force in zip(ids, weights * delta):
            mj.mj_applyFT(model, data, force, torque, data.xpos[j], j, grad)
        nearest = {}
        for contact in data.contact:
            pair = tuple(contact.geom)
            if pair not in nearest or contact.dist < nearest[pair].dist:
                nearest[pair] = contact
        for contact in nearest.values():
            a, b = model.geom_bodyid[contact.geom]
            if a < ids[0] and b < ids[0]:
                continue
            clearance = 0.001 if min(a, b) >= ids[0] else 0.004
            distance = min(contact.dist - clearance, 0.0)
            force = 55 * distance * contact.frame[:3]
            energy += 55 * distance**2
            mj.mj_applyFT(model, data, -force, torque, contact.pos, a, grad)
            mj.mj_applyFT(model, data, force, torque, contact.pos, b, grad)
        g = grad[v:v+28]
        g[:3] /= 10
        u = z[3:6]
        # Integrate the angular gradient along the rotation increment.
        samples = Rotation.from_rotvec(np.outer([0, 0.5, 1], u)).apply(g[3:6])
        g[3:6] = np.array([1, 4, 1]) @ samples / 6
        return 0.5 * (energy + regularizer @ (z - x)**2), g + regularizer * (z - x)

    # Fit backward from the open pose, repeating the start to warm up the solve.
    first = 0 if side == "left" else 54
    last = len(target) - 1
    for frame in [last, last, *range(last, first - 1, -1)]:
        data.qpos[:3], data.qpos[3:7] = tool_xyz[frame], tool_rot[frame]
        plan = minimize(objective, x, method="L-BFGS-B", jac=True, bounds=bounds,
                        options={"maxiter": 90, "gtol": 1e-7, "ftol": 1e-11})
        x = plan.x
        rot = rot * Rotation.from_rotvec(x[3:6])
        x[3:6] = 0
        path[frame] = np.r_[x[:3] / 10, rot.as_quat(scalar_first=True), x[6:]]
    if side == "left":
        path[:, :3] += [-0.008, 0, 0.004]
    path[:first] = path[first]
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    np.savez(args.output, **{side: fit_hand(task, side) for side in task.hand_sides})


if __name__ == "__main__":
    main()
