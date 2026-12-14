"""Build the kinematic reference plan (wrist poses + finger joints per 30 Hz frame) from the task's MANO demo."""
import numpy as np
import mujoco
import h2r_io
from keypoint_ik import solve_sequence_lsq

MANO21 = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
MANO_AXES = {"right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
             "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)}


def build_plan(task_dir):
    task = h2r_io.load_task(task_dir)
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    sem = task.robot.semantics
    sides = list(task.hand_sides)
    targets = {s: np.asarray(task.demo.hands[s].joints_m)[:, MANO21] for s in sides}
    fingers = {s: sem["hands"][s]["fingers"]["joints"] for s in sides}
    q0 = model.qpos0.copy()
    quats = {s: mano_wrist_quats(task, s) for s in sides}
    init = {s: np.c_[targets[s][:, 0], quats[s]] for s in sides}
    plan, errs = solve_sequence_lsq(model, sides, fingers, targets, init)
    return task, model, plan, errs, targets


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    return q


def mano_wrist_quats(task, side):
    """Wrist frame orientation implied by the MANO global rotation and the bench's axis correspondence."""
    mq = np.asarray(task.demo.arrays[f"{side}_mano_quat"])[:, 0]
    A = MANO_AXES[side]
    return np.array([mat_to_quat(quat_to_mat(q) @ A.T) for q in mq])
