"""Build the reference (human keypoints, object poses) from a task and run the IK retargeting."""

import numpy as np
import mujoco
import h2r_io

MANO_INDICES = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
# Benchmark correspondence (conf/evaluation/hands/sharpa_wave/correspondence.yaml): MANO axes in the wrist frame.
MANO_AXES = {"right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
             "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)}


def load_reference(task):
    demo = task.demo
    ref = {"time_s": np.asarray(demo.time_s)}
    for side in task.hand_sides:
        h = demo.hands[side]
        ref[f"hand_{side}_keypoints_m"] = np.asarray(h.joints_m)[:, MANO_INDICES]
        ref[f"human_{side}_wrist_position_m"] = np.asarray(h.mano_trans)
        ref[f"human_{side}_wrist_wxyz"] = np.asarray(h.mano_quat)[:, 0]
    for part in demo.part_order:
        p, q = demo.part_pose(part)
        ref[f"obj_{part}_pos"] = np.asarray(p)
        ref[f"obj_{part}_quat"] = np.asarray(q)
    return ref


def load_model(task):
    return mujoco.MjModel.from_xml_path(str(task.scene_xml))


if __name__ == "__main__":
    import sys
    from retarget_ik import retarget
    task = h2r_io.load_task(sys.argv[1])
    model = load_model(task)
    ref = load_reference(task)
    plan = retarget(model, task.robot.semantics, ref, MANO_AXES, task.hand_sides)
    np.savez(sys.argv[2], **{f"{s}_wrist": plan[s][0] for s in plan}, **{f"{s}_fingers": plan[s][1] for s in plan})
