"""Offline plan: per-frame robot hand configuration from the MANO reference (IK + contact shaping + grip)."""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

from retarget_ik import HandIK, MANO_INDICES


def build_plan(task, side, contact_w=3.0, log=print):
    """Returns dict with time_s (T,), wrist_pos (T,3), wrist_quat (T,4 wxyz), fingers (T,22), finger_names."""
    demo = task.demo
    hand = demo.hands[side]
    part = demo.part_order[0]
    obj_body = task.demo.objects[part].root_body if part in task.demo.objects else f"object_{part}"
    ik = HandIK(task.scene_xml, side, obj_body)
    target = hand.joints_m[:, MANO_INDICES]
    p, q = demo.part_pose(part)
    pos, quat = ik.wrist_guess(hand.mano_trans[0], hand.mano_quat[0, 0])
    ik.set_wrist(pos, quat)
    qs, prev = [], None
    for i in range(len(target)):
        qq = ik.solve(target[i], q_init=prev, obj_pose=np.r_[p[i], q[i]], iters=100 if i == 0 else 30,
                      contact_w=contact_w)
        qs.append(qq)
        prev = qq.copy()
    qs = np.array(qs)
    a = ik.wrist_qadr
    quats = qs[:, a + 3:a + 7].copy()
    for i in range(1, len(quats)):  # sign continuity
        if np.dot(quats[i], quats[i - 1]) < 0:
            quats[i] *= -1
    return {"time_s": np.asarray(demo.time_s, float), "wrist_pos": qs[:, a:a + 3], "wrist_quat": quats,
            "fingers": qs[:, ik.finger_qadr], "finger_names": ik.finger_names,
            "finger_lo": ik.lo, "finger_hi": ik.hi, "qpos": qs,
            "obj_pos": p, "obj_quat": q}
