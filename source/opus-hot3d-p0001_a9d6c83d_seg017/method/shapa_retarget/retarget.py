"""Keypoint IK retargeting of MANO-21 human hands to the Sharpa Wave free-wrist hands.

For every 30 Hz reference frame and every participating hand, solves a damped least-squares problem over the wrist
world pose (6 DoF) and the 22 finger joints so that the 21 benchmark-corresponding robot keypoints (wrist frame
origin + 20 finger body origins) match the human MANO keypoints. Warm-started from the previous frame, with a
temporal smoothness regulariser.
"""

import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

# MANO stores wrist, index, middle, pinky, ring, thumb joints, then five tips -> wrist, thumb..pinky (4 each)
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
KEYPOINT_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
MANO_AXES = {"right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float),
             "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)}
TIP_IDX = [4, 8, 12, 16, 20]


class HandModel:
    def __init__(self, scene_xml, side):
        self.model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.data = mujoco.MjData(self.model)
        self.side = side
        m = self.model
        self.wrist_joint = f"{side}_wrist_joint"
        self.wrist_qadr = m.jnt_qposadr[m.joint(self.wrist_joint).id]
        self.finger_joints = [m.joint(i).name for i in range(m.njnt)
                              if m.joint(i).name.startswith(side + "_") and m.joint(i).name != self.wrist_joint]
        self.finger_qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in self.finger_joints])
        self.lo = np.array([m.jnt_range[m.joint(n).id][0] for n in self.finger_joints])
        self.hi = np.array([m.jnt_range[m.joint(n).id][1] for n in self.finger_joints])
        self.wrist_body = m.body(f"{side}_hand_C_MC").id
        self.kp_bodies = [m.body(f"{side}_{b}").id for f in FINGERS for b in KEYPOINT_BODIES[f]]

    def keypoints(self, pos, rotvec, fingers):
        d = self.data
        a = self.wrist_qadr
        d.qpos[a:a + 3] = pos
        d.qpos[a + 3:a + 7] = R.from_rotvec(rotvec).as_quat(scalar_first=True)
        d.qpos[self.finger_qadr] = fingers
        mujoco.mj_kinematics(self.model, d)
        out = np.empty((21, 3))
        out[0] = d.xpos[self.wrist_body]
        out[1:] = d.xpos[self.kp_bodies]
        return out


def human_keypoints(demo, side):
    return np.asarray(demo.hands[side].joints_m)[:, MANO_KEYPOINT_INDICES]


def human_wrist_rotation(demo, side):
    q = np.asarray(demo.hands[side].mano_quat)[:, 0]  # wxyz world rotation of the MANO wrist
    Rm = R.from_quat(q, scalar_first=True).as_matrix()
    return Rm @ MANO_AXES[side].T  # wrist measurement frame rotation


def solve_hand(scene_xml, demo, side, smooth=0.3, tip_weight=2.0, log=print):
    hm = HandModel(scene_xml, side)
    target = human_keypoints(demo, side)
    Rw = human_wrist_rotation(demo, side)
    T = len(target)
    w = np.ones(21)
    w[TIP_IDX] = tip_weight
    w[0] = 3.0
    lo = np.concatenate([[-np.inf] * 6, hm.lo])
    hi = np.concatenate([[np.inf] * 6, hm.hi])
    x = np.concatenate([target[0, 0], R.from_matrix(Rw[0]).as_rotvec(), np.clip(0.2, hm.lo, hm.hi)])
    sol = np.zeros((T, 6 + len(hm.finger_joints)))
    errs = np.zeros((T, 2))
    for t in range(T):
        prev = x.copy()
        if t == 0:
            prev_w = 0.0
        else:
            prev_w = smooth
        # re-anchor orientation to the human wrist on the first frame
        def res(v):
            k = hm.keypoints(v[:3], v[3:6], v[6:])
            r = ((k - target[t]) * w[:, None]).ravel()
            reg = prev_w * np.concatenate([(v[:3] - prev[:3]) * 3, (v[3:6] - prev[3:6]) * 0.1, (v[6:] - prev[6:]) * 0.02])
            return np.concatenate([r, reg])
        x0 = np.clip(x, lo + 1e-9, hi - 1e-9)
        r = least_squares(res, x0, bounds=(lo, hi), method="trf", x_scale="jac", max_nfev=200 if t == 0 else 60)
        x = r.x
        # keep rotation vector continuous
        sol[t] = x
        k = hm.keypoints(x[:3], x[3:6], x[6:])
        d = np.linalg.norm(k - target[t], axis=1)
        errs[t] = d.mean(), d[TIP_IDX].mean()
    log(f"{side}: keypoint err mean {errs[:, 0].mean():.4f} max {errs[:, 0].max():.4f}; "
        f"tip mean {errs[:, 1].mean():.4f} max {errs[:, 1].max():.4f}")
    pos = sol[:, :3]
    quat = R.from_rotvec(sol[:, 3:6]).as_quat(scalar_first=True)
    for i in range(1, T):  # sign continuity
        if np.dot(quat[i], quat[i - 1]) < 0:
            quat[i] = -quat[i]
    return {"pos": pos, "quat": quat, "fingers": sol[:, 6:], "finger_joints": hm.finger_joints, "errs": errs}
