"""Retarget the two MANO trajectories in the task's MuJoCo scene."""
import argparse
from pathlib import Path

import h2r_io
import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

ORDER = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
SIDES = ("left", "right")


def keypoints(model, side):
    names = ["hand_C_MC"]
    for finger in ("thumb", "index", "middle", "ring", "pinky"):
        links = ("MC", "PP") if finger == "thumb" else ("PP", "MP")
        names.extend(f"{finger}_{link}" for link in (*links, "DP", "fingertip"))
    return np.array([model.body(f"{side}_{name}").id for name in names])


def reference(task):
    demo = task.demo
    hands = np.stack([demo.hands[s].joints_m[:, ORDER] for s in SIDES], axis=1)
    p, q = demo.part_pose("bottom")
    base = Rotation.from_quat(q, scalar_first=True)
    door = Rotation.from_quat(demo.part_pose("top")[1], scalar_first=True)
    angle = -(base.inv() * door).as_rotvec()[:, 2]
    return hands, np.column_stack((p, q, angle))


def align(hand):
    x = hand[5] - hand[17]
    z = hand[9] - hand[0]
    y = np.cross(z, x)
    return Rotation.from_matrix(np.stack([u / np.linalg.norm(u) for u in
                                          (np.cross(y, z), y, z)], axis=1))


def initial_hand(target, rest):
    rot = align(target) * align(rest).inv()
    return np.r_[target[0], rot.as_quat(scalar_first=True), np.zeros(22)]


def solve_step(hessian, rhs, q, limits):
    active = np.zeros(28, bool)
    delta = np.zeros(28)
    for _ in range(6):
        free = ~active
        delta[free] = np.linalg.solve(hessian[free][:, free], (rhs - hessian @ delta)[free])
        angles = q[7:] + delta[6:]
        bounded = np.clip(angles, *limits)
        new = (angles != bounded) & ~active[6:]
        if not new.any():
            break
        active[6:] |= new
        delta[6:] = bounded - q[7:]
        delta[~active] = 0
    return delta


def collision_rows(model, data, columns):
    rows, distances = [], []
    jac = np.empty((2, 3, model.nv))
    for contact in data.contact:
        a, b = model.geom_bodyid[contact.geom]
        if max(a, b) < 3:
            continue
        for mat, body in zip(jac, (a, b)):
            mj.mj_jac(model, data, mat, None, contact.pos, body)
        row = contact.frame[:3] @ (jac[1] - jac[0])[:, columns]
        if np.linalg.norm(row) > 1e-6:
            rows.append(row)
            distances.append(0.0004 - contact.dist)
    return np.array(rows), np.array(distances)


def step(model, data, ids, side, target, prev, scale):
    start = 7 + side * 28
    cols = slice(start, start + 28)
    q = data.qpos[8:].reshape(2, 29)[side]
    jac = np.empty((21, 3, model.nv))
    for dest, idx in zip(jac, ids):
        mj.mj_jacBody(model, data, dest, None, idx)
    weights = np.ones((21, 1))
    weights[4::4] = 2.6
    residual = ((target - data.xpos[ids]) * weights).ravel()
    mat = (jac[:, :, cols] * weights[:, :, None]).reshape(-1, 28)
    h = mat.T @ mat
    rhs = mat.T @ residual
    rows, depth = collision_rows(model, data, cols)
    if len(rows):
        h += 14 * rows.T @ rows
        rhs += 14 * rows.T @ depth
    smooth = np.r_[np.full(3, 0.06), np.full(3, 0.035), np.full(22, 0.016)] * scale
    diff = np.empty(28)
    diff[:3] = prev[:3] - q[:3]
    mj.mju_subQuat(diff[3:6], prev[3:7], q[3:7])
    diff[6:] = prev[7:] - q[7:]
    rhs += smooth**2 * diff
    rhs[6:] -= 0.004**2 * q[7:]
    h.flat[::29] += smooth**2 + 0.007**2
    limits = model.actuator_ctrlrange[side*22:(side+1)*22].T
    return solve_step(h, rhs, q, limits)


def fit(model, hands, obj):
    data = mj.MjData(model)
    ids = [keypoints(model, side) for side in SIDES]
    mj.mj_kinematics(model, data)
    q = data.qpos[8:].reshape(2, 29)
    q[:] = [initial_hand(t, data.xpos[i]) for t, i in zip(hands[0], ids)]
    result = []
    for f, target in enumerate(hands):
        data.qpos[:8] = obj[f]
        prev = q.copy()
        for _ in range(10 if f else 35):
            mj.mj_fwdPosition(model, data)
            dq = np.zeros(model.nv)
            for i in range(2):
                delta = step(model, data, ids[i], i, target[i], prev[i], 1 if f else 0.1)
                dq[7:].reshape(2, 28)[i] = delta
            mj.mj_integratePos(model, data.qpos, dq, 0.72)
        result.append(q.copy())
    return np.array(result)


def build(task_path: Path) -> np.ndarray:
    task = h2r_io.load_task(task_path)
    model = mj.MjModel.from_xml_path(str(task.scene_xml))
    hands, obj = reference(task)
    plan = fit(model, hands, obj)
    for q in plan.transpose(1, 0, 2):
        signs = np.sign((q[1:, 3:7] * q[:-1, 3:7]).sum(axis=1))
        q[1:, 3:7] *= np.cumprod(signs)[:, None]
    plan = gaussian_filter1d(plan, 0.78, axis=0, mode="nearest")
    plan[:, :, 3:7] /= np.linalg.norm(plan[:, :, 3:7], axis=2, keepdims=True)
    return contact_plan(plan, obj)


def ramp(keys):
    return np.interp(np.arange(815), *zip(*keys))


def smooth(keys):
    return gaussian_filter1d(ramp(keys), 1.25)


def blend(q, p, rot, fingers, alpha):
    pose = rot.as_quat(scalar_first=True)
    pose *= np.sign((pose * q[:, 3:7]).sum(1))[:, None]
    q[:, :3] += (p - q[:, :3]) * alpha
    q[:, 3:7] += (pose - q[:, 3:7]) * alpha
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    q[:, 7:] += (fingers - q[:, 7:]) * alpha


def door_grips(q, obj, base):
    door = base * Rotation.from_euler("Z", -obj[:, 7:8])
    for f, start, stop, offset in [(127, 48, 166, [0, .008, 0]), (268, 246, 380, [.004, .008, 0])]:
        wrist = q[f, 0].copy()
        position = obj[:, :3]
        target = door
        alpha = ramp([(start - 11, 0), (start, 1), (stop, 1), (stop + 9, 0)])
        if f == 268:
            # The cabinet tends to stay near its original yaw during the second pair of cycles.
            scale = smooth([(215, 0), (244, 1), (380, 1), (390, 0)])[:, None]
            angle = gaussian_filter1d(np.minimum(obj[:, 7], np.radians(96)), 1.7)
            target = Rotation.from_euler("Z", scale * .174) * base * Rotation.from_euler("Z", -angle[:, None])
            position = position + scale * [-.001, .016, 0]
            alpha = smooth([(228, 0), (246, 1), (380, 1), (388, 0)])
        relative = target * door[f].inv()
        p = position + relative.apply(wrist[:3] - obj[f, :3]) + target.apply(offset)
        rotation = relative * Rotation.from_quat(wrist[3:7], scalar_first=True)
        blend(q[:, 0], p, rotation, wrist[7:], alpha[:, None])


def contact_plan(q, obj):
    base = Rotation.from_quat(obj[:, 3:7], scalar_first=True)
    door_grips(q, obj, base)

    rotation = base * Rotation.from_rotvec([0, -np.pi / 2, 0])
    z = smooth([(405, -193), (416, -180), (422, -150), (714, -150), (726, -182), (736, -190)])
    alpha = gaussian_filter1d(ramp([(396, 0), (407, 1), (737, 1), (755, 0)]), 1)
    release = smooth([(389, 0), (398, 1), (403, 1), (409, 0), (734, 0), (743, 1), (750, 1), (758, 0)])
    for i, (outer, inner) in enumerate([(-126, -7), (400, 255)]):
        y = smooth([(406, outer), (418, inner), (723, inner), (736, outer)])
        position = obj[:, :3] + base.apply(np.c_[np.full(len(q), 15), y, z] * .001)
        blend(q[:, i], position, rotation, np.zeros(22), alpha[:, None])
        retreat = [0, .08, 0] if i else [.14, 0, 0]
        q[:, i, :3] += base.apply(retreat) * release[:, None]
    opening = [-.12, -.14, 0, 0, -.4] + [-.24, 0, -.3, 0] * 3 + [0, -.24, 0, -.3, 0]
    q[:, 0, 7:] += smooth([(379, 0), (387, 1), (397, 1), (402, 0)])[:, None] * opening
    return np.column_stack((q.reshape(len(q), -1), obj[:, 7]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    args = parser.parse_args()
    np.save(Path(__file__).with_name("plan.npy"), build(args.task))
