"""Kinematics helpers for the vw_free_sharpa_wave robot hand on one h2r task."""
import json
import numpy as np
import mujoco
import h2r_io

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# The bench's keypoint bodies (conf/evaluation/hands/sharpa_wave/keypoints.yaml), base -> tip per finger.
KEYPOINT_PATTERNS = {
    "thumb": ("{s}_thumb_MC", "{s}_thumb_PP", "{s}_thumb_DP", "{s}_thumb_fingertip"),
    "index": ("{s}_index_PP", "{s}_index_MP", "{s}_index_DP", "{s}_index_fingertip"),
    "middle": ("{s}_middle_PP", "{s}_middle_MP", "{s}_middle_DP", "{s}_middle_fingertip"),
    "ring": ("{s}_ring_PP", "{s}_ring_MP", "{s}_ring_DP", "{s}_ring_fingertip"),
    "pinky": ("{s}_pinky_PP", "{s}_pinky_MP", "{s}_pinky_DP", "{s}_pinky_fingertip"),
}
# The bench's fingertip correspondence (conf/evaluation/hands/sharpa_wave/correspondence.yaml).
TIP_POINTS = {
    "thumb": ("{s}_thumb_fingertip", np.array([0.001396, 0.0, 0.000319])),
    "index": ("{s}_index_fingertip", np.array([0.003567, 0.0, -0.001245])),
    "middle": ("{s}_middle_fingertip", np.array([0.003567, 0.0, -0.001245])),
    "ring": ("{s}_ring_fingertip", np.array([0.003567, 0.0, -0.001245])),
    "pinky": ("{s}_pinky_fingertip", np.array([0.003567, 0.0, -0.001245])),
}
# MANO wrist axes in the wrist measurement frame (correspondence.yaml).
MANO_AXES = {
    "right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], dtype=float),
    "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=float),
}
# MANO joint -> keypoint ordering used by the bench (specification.MANO_KEYPOINT_INDICES).
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
# MANO vertices the bench uses as the human fingertip reference (thumb, index, middle, ring, pinky).
MANO_TIP_VERTICES = (766, 327, 442, 578, 694)


class HandKinematics:
    """One hand of the assembled task model: joint addresses, keypoint bodies and FK/IK."""

    def __init__(self, model, semantics, side):
        self.model = model
        self.data = mujoco.MjData(model)
        self.side = side
        hand = semantics["hands"][side]
        self.wrist_body = hand["wrist_body"]
        self.wrist_id = model.body(self.wrist_body).id
        self.arm_joint = hand["arm"]["joints"][0]
        self.finger_joints = list(hand["fingers"]["joints"])
        self.finger_qpos = np.array([int(model.joint(n).qposadr[0]) for n in self.finger_joints])
        self.finger_dof = np.array([int(model.joint(n).dofadr[0]) for n in self.finger_joints])
        lo = np.array([model.joint(n).range[0] for n in self.finger_joints], dtype=float)
        hi = np.array([model.joint(n).range[1] for n in self.finger_joints], dtype=float)
        self.lo, self.hi = lo, hi
        self.keypoint_ids = np.array([model.body(p.format(s=side)).id
                                      for f in FINGERS for p in KEYPOINT_PATTERNS[f]], dtype=int)
        self.keypoint_names = [p.format(s=side) for f in FINGERS for p in KEYPOINT_PATTERNS[f]]
        self.tip_ids = np.array([model.body(TIP_POINTS[f][0].format(s=side)).id for f in FINGERS], dtype=int)
        self.tip_offsets = np.stack([TIP_POINTS[f][1] for f in FINGERS])
        self.wrist_qpos = int(model.joint(self.arm_joint).qposadr[0])

    # --- forward kinematics -------------------------------------------------------------
    def set_pose(self, position, quaternion):
        self.data.qpos[self.wrist_qpos:self.wrist_qpos + 3] = position
        self.data.qpos[self.wrist_qpos + 3:self.wrist_qpos + 7] = quaternion

    def forward(self, pose, fingers, data=None):
        data = self.data if data is None else data
        data.qpos[self.wrist_qpos:self.wrist_qpos + 3] = pose[:3]
        data.qpos[self.wrist_qpos + 3:self.wrist_qpos + 7] = pose[3:]
        data.qpos[self.finger_qpos] = fingers
        mujoco.mj_kinematics(self.model, data)
        mujoco.mj_comPos(self.model, data)
        return data

    def keypoints(self, data=None):
        data = self.data if data is None else data
        return data.xpos[self.keypoint_ids].copy()

    def fingertips(self, data=None):
        data = self.data if data is None else data
        return data.xpos[self.tip_ids] + np.einsum("nij,nj->ni", data.xmat[self.tip_ids].reshape(-1, 3, 3),
                                                   self.tip_offsets)

    def wrist_pose(self, data=None):
        data = self.data if data is None else data
        xmat = data.xmat[self.wrist_id].reshape(3, 3)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, data.xmat[self.wrist_id])
        return np.r_[data.xpos[self.wrist_id], quat]

    def tip_jacobian(self, data=None):
        """(5, 3, nfinger) world Jacobian of the contact-pad points."""
        data = self.data if data is None else data
        nv = self.model.nv
        jacp = np.zeros((3, nv))
        jacr = np.zeros((3, nv))
        rows = []
        for body_id, offset in zip(self.tip_ids, self.tip_offsets):
            mujoco.mj_jacBody(self.model, data, jacp, jacr, int(body_id))
            rot = data.xmat[int(body_id)].reshape(3, 3)
            r = rot @ offset
            rx, ry, rz = r
            jp = jacp + np.stack([jacr[1] * rz - jacr[2] * ry,
                                  jacr[2] * rx - jacr[0] * rz,
                                  jacr[0] * ry - jacr[1] * rx])
            rows.append(jp[:, self.finger_dof])
        return np.stack(rows)

    def floor_points(self, data=None):
        """Points that must not pass through the table: the finger skeleton (every keypoint) plus the pads."""
        data = self.data if data is None else data
        return np.vstack([self.fingertips(data), data.xpos[self.keypoint_ids]])

    def floor_jacobian(self, data=None):
        data = self.data if data is None else data
        nv = self.model.nv
        jacp = np.zeros((3, nv))
        jacr = np.zeros((3, nv))
        rows = []
        for body_id, offset in zip(np.r_[self.tip_ids, self.keypoint_ids],
                                  np.vstack([self.tip_offsets, np.zeros((len(self.keypoint_ids), 3))])):
            mujoco.mj_jacBody(self.model, data, jacp, jacr, int(body_id))
            rot = data.xmat[int(body_id)].reshape(3, 3)
            r = rot @ offset
            if np.any(offset):
                rx, ry, rz = r
                jp = jacp + np.stack([jacr[1] * rz - jacr[2] * ry,
                                      jacr[2] * rx - jacr[0] * rz,
                                      jacr[0] * ry - jacr[1] * rx])
            else:
                jp = jacp
            rows.append(jp[2, self.finger_dof])
        return np.stack(rows)

    # --- jacobian of the finger keypoints -----------------------------------------------
    def keypoint_jacobian(self, data=None):
        """(20, 3, nfinger) world position Jacobian of the keypoint bodies over the finger joints."""
        data = self.data if data is None else data
        nv = self.model.nv
        jacp = np.zeros((3, nv))
        out = np.zeros((len(self.keypoint_ids), 3, len(self.finger_joints)))
        for i, body in enumerate(self.keypoint_ids):
            mujoco.mj_jacBody(self.model, data, jacp, None, int(body))
            out[i] = jacp[:, self.finger_dof]
        return out


def load(path):
    task = h2r_io.load_task(path)
    model = mujoco.MjModel.from_xml_path(str(task.path / task.scene))
    return task, model
