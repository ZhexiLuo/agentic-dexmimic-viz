"""Kinematic retargeting of the MANO reference to the Sharpa Wave hand.

Per frame, solve a bounded least-squares IK over the free wrist pose (position + rotation offset from the
human wrist frame) and the 22 finger joints so that the robot's 21 benchmark keypoints match the human
reference keypoints. Frames are warm-started from the previous solution and the result is smoothed.
"""
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

# Columns: MANO axes expressed in the left wrist measurement frame (benchmark correspondence).
MANO_AXES_LEFT = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)
KEYPOINT_BODIES = ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip",
                   "index_PP", "index_MP", "index_DP", "index_fingertip",
                   "middle_PP", "middle_MP", "middle_DP", "middle_fingertip",
                   "ring_PP", "ring_MP", "ring_DP", "ring_fingertip",
                   "pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"]
TIPS = [4, 8, 12, 16, 20]


class HandModel:
    def __init__(self, scene_xml, side="left"):
        self.model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.side = side
        self.wrist_jnt = m.joint(f"{side}_wrist_joint")
        self.wrist_qadr = int(self.wrist_jnt.qposadr[0])
        self.wrist_body = m.body(f"{side}_hand_C_MC").id
        self.kp_bodies = [m.body(f"{side}_{b}").id for b in KEYPOINT_BODIES]
        names = [m.joint(i).name for i in range(m.njnt)]
        self.finger_names = [n for n in names if n.startswith(f"{side}_") and n != f"{side}_wrist_joint"]
        self.finger_qadr = np.array([m.joint(n).qposadr[0] for n in self.finger_names])
        self.finger_lo = np.array([m.joint(n).range[0] for n in self.finger_names])
        self.finger_hi = np.array([m.joint(n).range[1] for n in self.finger_names])

    def keypoints(self, pos, quat_wxyz, fingers):
        d = self.data
        d.qpos[self.wrist_qadr:self.wrist_qadr + 3] = pos
        d.qpos[self.wrist_qadr + 3:self.wrist_qadr + 7] = quat_wxyz
        d.qpos[self.finger_qadr] = fingers
        mujoco.mj_kinematics(self.model, d)
        return np.vstack([d.xpos[self.wrist_body][None], d.xpos[self.kp_bodies]])


def human_wrist_rotation(wxyz):
    """Robot wrist-frame rotation corresponding to the MANO global rotation."""
    return R.from_quat(wxyz, scalar_first=True) * R.from_matrix(MANO_AXES_LEFT.T)


def solve(hand, ref_kp, wrist_pos, wrist_rot, x0=None, w_tip=2.0, w_wrist_rot=0.02, w_reg=0.01):
    """IK for one frame. x = [dpos(3), drotvec(3) in wrist frame, fingers(22)]."""
    nf = len(hand.finger_names)
    if x0 is None:
        x0 = np.zeros(6 + nf)
        x0[6:] = np.clip(0.3, hand.finger_lo, hand.finger_hi)
    weights = np.ones(21)
    weights[TIPS] = w_tip

    def residual(x):
        rot = wrist_rot * R.from_rotvec(x[3:6])
        kp = hand.keypoints(wrist_pos + x[:3], rot.as_quat(scalar_first=True), x[6:])
        r = ((kp - ref_kp) * weights[:, None]).ravel()
        return np.concatenate([r, w_wrist_rot * x[3:6], w_reg * x[:3], w_reg * 0.1 * x[6:]])

    lo = np.concatenate([[-0.05] * 3, [-0.8] * 3, hand.finger_lo])
    hi = np.concatenate([[0.05] * 3, [0.8] * 3, hand.finger_hi])
    res = least_squares(residual, np.clip(x0, lo + 1e-9, hi - 1e-9), bounds=(lo, hi), method="trf",
                        max_nfev=200, xtol=1e-6, ftol=1e-8)
    return res.x


def retarget(scene_xml, grid_reference):
    hand = HandModel(scene_xml)
    z = np.load(grid_reference)
    ref = z["hand_left_keypoints_m"]
    wp = z["human_left_wrist_position_m"]
    wq = z["human_left_wrist_wxyz"]
    n = len(ref)
    out_pos = np.zeros((n, 3))
    out_quat = np.zeros((n, 4))
    out_f = np.zeros((n, len(hand.finger_names)))
    errs = np.zeros((n, 2))
    x = None
    for i in range(n):
        rot = human_wrist_rotation(wq[i])
        x = solve(hand, ref[i], wp[i], rot, x)
        q = (rot * R.from_rotvec(x[3:6])).as_quat(scalar_first=True)
        out_pos[i], out_quat[i], out_f[i] = wp[i] + x[:3], q, x[6:]
        kp = hand.keypoints(out_pos[i], q, out_f[i])
        e = np.linalg.norm(kp - ref[i], axis=1)
        errs[i] = e.mean(), e[TIPS].mean()
    return dict(wrist_pos=out_pos, wrist_quat=out_quat, fingers=out_f, finger_names=hand.finger_names,
                kp_err=errs, time_s=z["time_s"])


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--grid", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = retarget(Path(a.task) / "scene.xml", a.grid)
    print("kp err mean/max", r["kp_err"][:, 0].mean(), r["kp_err"][:, 0].max(),
          "tip mean/max", r["kp_err"][:, 1].mean(), r["kp_err"][:, 1].max())
    np.savez(a.out, **{k: np.asarray(v) for k, v in r.items()})
