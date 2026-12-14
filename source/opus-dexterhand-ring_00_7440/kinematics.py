"""MuJoCo forward/inverse kinematics for one robot hand against 21 Cartesian keypoints.

The robot model is the task's own assembled MuJoCo scene, so the kinematics used here are the
ones the evaluation scores. A hand keypoint is the origin of a body (see `handmap`), except the
wrist keypoint, which is the wrist measurement frame (the wrist body origin plus its offset).
"""

import numpy as np
import mujoco
from scipy.spatial.transform import Rotation


class HandKinematics:
    """Kinematics of one hand of the task model, with the free wrist driven by a world pose."""

    def __init__(self, scene_xml, hand_semantics, keypoint_bodies, side):
        self.model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.data = mujoco.MjData(self.model)
        self.side = side
        model = self.model
        self.wrist_body = model.body(hand_semantics["wrist_body"]).id
        frame = np.asarray(hand_semantics["wrist_frame_in_body"], dtype=float)
        self.wrist_offset = frame[:3]
        self.wrist_rotation = Rotation.from_quat(frame[3:], scalar_first=True).as_matrix()
        arm = hand_semantics["arm"]["joints"]
        if len(arm) != 1:
            raise ValueError("expected exactly one free wrist joint per hand")
        self.pose_joint = arm[0]
        self.pose_adr = int(model.jnt_qposadr[model.joint(self.pose_joint).id])
        self.finger_joints = list(hand_semantics["fingers"]["joints"])
        self.qadr = np.array([model.jnt_qposadr[model.joint(n).id] for n in self.finger_joints], dtype=int)
        self.dadr = np.array([model.jnt_dofadr[model.joint(n).id] for n in self.finger_joints], dtype=int)
        self.limits = np.array([model.jnt_range[model.joint(n).id] for n in self.finger_joints], dtype=float)
        self.key_bodies = [model.body(f"{side}_{name}").id for name in keypoint_bodies]
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    # -- state -------------------------------------------------------------------------------
    def set_wrist_pose(self, pose7):
        self.data.qpos[self.pose_adr:self.pose_adr + 7] = pose7

    def set_fingers(self, q):
        self.data.qpos[self.qadr] = q

    def forward(self):
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def wrist_keypoint(self):
        frame = self.data.xmat[self.wrist_body].reshape(3, 3)
        return self.data.xpos[self.wrist_body] + frame @ self.wrist_offset

    def keypoints(self, q=None):
        """World positions (21, 3) of the hand keypoints at finger joints `q` in the current wrist pose."""
        if q is not None:
            self.set_fingers(q)
        self.forward()
        return np.vstack([self.wrist_keypoint(), self.data.xpos[self.key_bodies]])

    def fingertip_points(self, offsets=None):
        """World positions of the five fingertip bodies (optionally offset inside each body)."""
        tips = self.data.xpos[self.key_bodies[3::4]] if offsets is None else np.stack(
            [self.data.xpos[b] + self.data.xmat[b].reshape(3, 3) @ o
             for b, o in zip(self.key_bodies[3::4], offsets)])
        return tips

    # -- inverse kinematics ------------------------------------------------------------------
    def finger_jacobian(self, weights):
        """Jacobian (60, n_finger) of the 20 finger keypoints at the current state."""
        jac = np.empty((3 * len(self.key_bodies), self.model.nv))
        for k, body in enumerate(self.key_bodies):
            mujoco.mj_jacBody(self.model, self.data, self._jacp, self._jacr, body)
            jac[3 * k:3 * k + 3] = self._jacp
        return jac[:, self.dadr] * np.repeat(weights, 3)[:, None]

    def ik(self, target20, q0, weights=None, iters=60, damp=1e-2, step=1.0, tol=1e-7):
        """Damped least squares on the 20 finger keypoints; returns joint angles and final distances."""
        n = len(self.key_bodies)
        weights = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
        q = np.array(q0, dtype=float, copy=True)
        eye = np.eye(len(self.qadr))
        for _ in range(iters):
            self.set_fingers(q)
            self.forward()
            jac = self.finger_jacobian(weights)
            error = (target20 - self.data.xpos[self.key_bodies]).reshape(-1)
            delta = np.linalg.solve(jac.T @ jac + damp * eye, jac.T @ (np.repeat(weights, 3) * error))
            q = np.clip(q + step * delta, self.limits[:, 0], self.limits[:, 1])
            if np.abs(delta).max() < tol:
                break
        self.set_fingers(q)
        self.forward()
        return q, np.linalg.norm(self.data.xpos[self.key_bodies] - target20, axis=1)
