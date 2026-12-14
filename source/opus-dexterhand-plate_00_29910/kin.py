"""Kinematic helpers: task loading, MuJoCo forward kinematics of the left Sharpa hand, keypoint correspondence."""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

import h2r_io

SIDE = "left"
FINGERS = ["thumb", "index", "middle", "ring", "pinky"]
KEYPOINT_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
PAD_XYZ = {"thumb": [0.001396, 0.0, 0.000319]}
for _f in ["index", "middle", "ring", "pinky"]:
    PAD_XYZ[_f] = [0.003567, 0.0, -0.001245]
# Columns: MANO wrist axes expressed in the robot wrist measurement frame (bench correspondence, left hand).
MANO_AXES = {"left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float),
             "right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float)}


def wxyz_to_rot(q):
    q = np.asarray(q, float)
    return R.from_quat(q[..., [1, 2, 3, 0]])


def rot_to_wxyz(r):
    q = r.as_quat()
    return q[..., [3, 0, 1, 2]]


class Hand:
    def __init__(self, task_dir, side=SIDE):
        self.task = h2r_io.load_task(task_dir)
        self.side = side
        self.model = mujoco.MjModel.from_xml_path(str(self.task.path / "scene.xml"))
        self.data = mujoco.MjData(self.model)
        m = self.model
        sem = self.task.robot.semantics
        self.finger_joints = sem["hands"][side]["fingers"]["joints"]
        self.wrist_joint = sem["hands"][side]["arm"]["joints"][0]
        self.wrist_body = m.body(sem["hands"][side]["wrist_body"]).id
        self.fj_qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in self.finger_joints])
        self.fj_range = np.array([m.jnt_range[m.joint(n).id] for n in self.finger_joints])
        self.wj_qadr = m.jnt_qposadr[m.joint(self.wrist_joint).id]
        self.kp_bodies = [m.body(f"{side}_{b}").id for f in FINGERS for b in KEYPOINT_BODIES[f]]
        self.tip_bodies = [m.body(f"{side}_{f}_fingertip").id for f in FINGERS]
        self.pad_xyz = np.array([PAD_XYZ[f] for f in FINGERS])

    def set(self, qf, wrist_pos=None, wrist_wxyz=None):
        d = self.data
        if wrist_pos is not None:
            d.qpos[self.wj_qadr:self.wj_qadr + 3] = wrist_pos
            d.qpos[self.wj_qadr + 3:self.wj_qadr + 7] = wrist_wxyz
        d.qpos[self.fj_qadr] = qf
        mujoco.mj_kinematics(self.model, d)

    def local_points(self, qf):
        """Keypoints (21) and fingertip pad points (5) in the wrist frame for finger joints qf."""
        self.set(qf, np.zeros(3), np.array([1.0, 0, 0, 0]))
        d = self.data
        wp = d.xpos[self.wrist_body].copy()
        wr = d.xmat[self.wrist_body].reshape(3, 3).copy()
        kp = np.vstack([wp, d.xpos[self.kp_bodies]])
        pads = np.array([d.xpos[b] + d.xmat[b].reshape(3, 3) @ x for b, x in zip(self.tip_bodies, self.pad_xyz)])
        pad_n = np.array([d.xmat[b].reshape(3, 3)[:, 0] for b in self.tip_bodies])
        kp = (kp - wp) @ wr
        pads = (pads - wp) @ wr
        pad_n = pad_n @ wr
        return kp, pads, pad_n


def human_wrist(task, side=SIDE):
    """Robot wrist-frame poses corresponding to the human MANO wrist: positions (T,3), Rotation (T)."""
    h = task.demo.hands[side]
    rm = wxyz_to_rot(h.mano_quat[:, 0]).as_matrix()
    rw = rm @ MANO_AXES[side].T
    return h.mano_trans.copy(), R.from_matrix(rw)
