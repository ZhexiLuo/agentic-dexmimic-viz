"""Offline planning: reference keypoints -> robot joint trajectory (saved as plan.npz)."""

import json
import pathlib
import sys

import numpy as np
import mujoco

from keypoint_ik import solve_trajectory

MANO_AXES = {"right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
             "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)}


def quat_to_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def mat_to_quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.reshape(-1))
    return q


def load_reference(task_dir):
    """Hand keypoints (21 per hand, world) of the human reference at 30 Hz, built the same way as the bench."""
    import h2r_io
    task = h2r_io.load_task(task_dir)
    return task


def plan(task_dir, reference_npz, output):
    task_dir = pathlib.Path(task_dir)
    ref = np.load(reference_npz)
    model = mujoco.MjModel.from_xml_path(str(task_dir / "scene.xml"))
    sem = json.loads((task_dir / "compiled.json").read_text())
    sides = ("left", "right")
    finger_joints = {s: [n for n in sem["robot"]["joint_order"] if n.startswith(s) and n != f"{s}_wrist_joint"]
                     for s in sides}
    data = mujoco.MjData(model)
    q0 = data.qpos.copy()
    for s in sides:
        j = model.joint(f"{s}_wrist_joint")
        a = int(j.qposadr[0])
        Rm = quat_to_mat(ref[f"human_{s}_wrist_wxyz"][0])
        q0[a + 3:a + 7] = mat_to_quat(Rm @ MANO_AXES[s].T)
    targets = {s: ref[f"hand_{s}_keypoints_m"] for s in sides}
    qs, errs = solve_trajectory(model, sides, finger_joints, targets, q0)
    np.savez(output, qpos=qs, time_s=ref["time_s"], **{f"err_{s}": errs[s] for s in sides})
    for s in sides:
        e = errs[s]
        print(s, "kp mean max-frame %.4f  tip mean max-frame %.4f" % (e.mean(1).max(), e[:, [4, 8, 12, 16, 20]].mean(1).max()))
    return qs


if __name__ == "__main__":
    plan(sys.argv[1], sys.argv[2], sys.argv[3])
