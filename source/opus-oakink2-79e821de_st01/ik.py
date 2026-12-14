"""Robot hand kinematics, keypoints and the per-frame keypoint IK.

The bench scores a hand by the world positions of 21 points: the wrist measurement frame and the origins of
four bodies per finger (base to tip, `conf/evaluation/hands/sharpa_wave/keypoints.yaml`). This module fits the
wrist pose and the 22 finger joints of one hand to those 21 targets with a bounded least-squares solve on the
task's own MuJoCo model, so the robot's link geometry — not a link-length model of the human — sets the answer.
"""
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# Keypoint bodies per finger, base to tip; the wrist frame is the 21st point and is not listed here.
KEYPOINT_BODIES = {
    "thumb": ("thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"),
    "index": ("index_PP", "index_MP", "index_DP", "index_fingertip"),
    "middle": ("middle_PP", "middle_MP", "middle_DP", "middle_fingertip"),
    "ring": ("ring_PP", "ring_MP", "ring_DP", "ring_fingertip"),
    "pinky": ("pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"),
}
WRIST_BODY = "{side}_hand_C_MC"
TIP_INDICES = (4, 8, 12, 16, 20)


class Kinematics:
    """Forward kinematics of both hands of a task model, addressing joints by name."""

    def __init__(self, scene_xml):
        self.model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.data = mujoco.MjData(self.model)
        self.sides = ("left", "right")
        self.wrist_adr, self.finger_adr, self.finger_names, self.bodies, self.wrist_body = {}, {}, {}, {}, {}
        for side in self.sides:
            wrist = self.model.joint(f"{side}_wrist_joint")
            self.wrist_adr[side] = int(wrist.qposadr[0])
            names = [self.model.joint(i).name for i in range(self.model.njnt)
                     if self.model.joint(i).name.startswith(side + "_") and self.model.joint(i).name != wrist.name]
            names.sort(key=lambda name: int(self.model.joint(name).qposadr[0]))
            self.finger_names[side] = names
            self.finger_adr[side] = np.array([int(self.model.joint(name).qposadr[0]) for name in names])
            self.bodies[side] = [self.model.body(f"{side}_{body}").id
                                 for finger in FINGERS for body in KEYPOINT_BODIES[finger]]
            self.wrist_body[side] = self.model.body(WRIST_BODY.format(side=side)).id
        self.finger_low = np.array([self.model.jnt_range[self.model.joint(n).id][0]
                                    for side in self.sides for n in self.finger_names[side]])
        self.finger_high = np.array([self.model.jnt_range[self.model.joint(n).id][1]
                                     for side in self.sides for n in self.finger_names[side]])

    def bounds(self, side):
        start = 22 if side == "right" else 0
        return self.finger_low[start:start + 22], self.finger_high[start:start + 22]

    def set(self, wrist_wxyz, joints, side):
        """Write one hand's wrist pose (world xyz + wxyz) and finger joints into the model state."""
        address = self.wrist_adr[side]
        self.data.qpos[address:address + 7] = wrist_wxyz
        self.data.qpos[address + 3:address + 7] /= np.linalg.norm(self.data.qpos[address + 3:address + 7])
        self.data.qpos[self.finger_adr[side]] = joints

    def keypoints(self, side):
        """World positions (21, 3) of the wrist frame and the 20 finger keypoints."""
        mujoco.mj_kinematics(self.model, self.data)
        return np.vstack([self.data.xpos[self.wrist_body[side]], self.data.xpos[self.bodies[side]]])


def solve_hand(kinematics, side, target, joints_init, wrist_init, tip_weight=1.8, regularisation=1e-4):
    """Fit the wrist pose and 22 finger joints of one hand to 21 target keypoints.

    Parameters stay inside the joint ranges; the wrist position is free within the workspace box. The three
    wrist rotation coordinates are a rotation vector applied to `wrist_init`. Fingertips get `tip_weight` so a
    least-squares compromise favours the strict fingertip limit over the looser keypoint-mean limit.
    """
    low_fingers, high_fingers = kinematics.bounds(side)
    base_rotation = Rotation.from_quat(np.asarray(wrist_init[3:7], dtype=float), scalar_first=True)
    weights = np.ones(21)
    weights[list(TIP_INDICES)] = tip_weight

    def unpack(x):
        rotation = base_rotation * Rotation.from_rotvec(x[3:6])
        return np.r_[x[:3], rotation.as_quat(scalar_first=True)], x[6:]

    def residual(x):
        wrist, joints = unpack(x)
        kinematics.set(wrist, joints, side)
        error = (kinematics.keypoints(side) - target) * weights[:, None]
        return np.concatenate([error.ravel(), regularisation * (joints - joints_init)])

    x0 = np.clip(np.r_[wrist_init[:3], 0.0, 0.0, 0.0, joints_init],
                 np.r_[[-5.0] * 3, [-np.pi] * 3, low_fingers] + 1e-9,
                 np.r_[[5.0] * 3, [np.pi] * 3, high_fingers] - 1e-9)
    solution = least_squares(residual, x0, bounds=(np.r_[[-5.0] * 3, [-np.pi] * 3, low_fingers],
                                                  np.r_[[5.0] * 3, [np.pi] * 3, high_fingers]),
                             method="trf", xtol=1e-8, ftol=1e-8, max_nfev=200)
    wrist, joints = unpack(solution.x)
    kinematics.set(wrist, joints, side)
    error = np.linalg.norm(kinematics.keypoints(side) - target, axis=-1)
    return {"wrist": wrist, "joints": joints, "error": error,
            "keypoint_mean": float(error.mean()), "tip_mean": float(error[list(TIP_INDICES)].mean())}
