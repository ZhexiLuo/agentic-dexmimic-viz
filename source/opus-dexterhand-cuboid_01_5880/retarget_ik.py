"""Keypoint IK retargeting of the MANO reference hand onto the Sharpa Wave robot hand.

For every 30 Hz reference frame, a damped Gauss-Newton solve (MuJoCo body Jacobians) moves the free wrist
(6 DoF) and the 22 finger joints so that the robot's 21 benchmark hand keypoints (wrist frame + 4 bodies per
finger, conf/evaluation/hands/sharpa_wave/keypoints.yaml) match the MANO-21 reference keypoints. An optional
contact term pushes hand geoms out of the object placed at its reference pose, and an optional squeeze term
pulls the finger pads slightly into the object so the position servos press on it.
"""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R

# MANO-21 -> benchmark keypoint order (wrist, thumb, index, middle, ring, pinky; 4 points each).
MANO_INDICES = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
FINGERS = ["thumb", "index", "middle", "ring", "pinky"]
KEYPOINT_BODIES = {
    "thumb": ["thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip"],
    "index": ["index_PP", "index_MP", "index_DP", "index_fingertip"],
    "middle": ["middle_PP", "middle_MP", "middle_DP", "middle_fingertip"],
    "ring": ["ring_PP", "ring_MP", "ring_DP", "ring_fingertip"],
    "pinky": ["pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip"],
}
# Columns of the matrix are the MANO wrist axes expressed in the robot wrist frame (benchmark correspondence).
MANO_AXES = {"left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float),
             "right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], float)}


class HandIK:
    def __init__(self, scene_xml, side, object_body=None):
        self.model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.side = side
        self.wrist_body = m.body(f"{side}_hand_C_MC").id
        self.bodies = [self.wrist_body] + [m.body(f"{side}_{n}").id for f in FINGERS for n in KEYPOINT_BODIES[f]]
        wj = m.joint(f"{side}_wrist_joint")
        self.wrist_qadr, self.wrist_dadr = wj.qposadr[0], wj.dofadr[0]
        self.finger_joints = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
                              and m.joint(j).name.startswith(side + "_")]
        self.finger_qadr = np.array([m.jnt_qposadr[j] for j in self.finger_joints])
        self.finger_dadr = np.array([m.jnt_dofadr[j] for j in self.finger_joints])
        self.finger_names = [m.joint(j).name for j in self.finger_joints]
        self.lo = m.jnt_range[self.finger_joints, 0]
        self.hi = m.jnt_range[self.finger_joints, 1]
        self.dofs = np.concatenate([np.arange(self.wrist_dadr, self.wrist_dadr + 6), self.finger_dadr])
        # hand geoms (collision) of this side, for contact terms
        hand_bodies = set()
        for b in range(m.nbody):
            n = m.body(b).name
            if n.startswith(side + "_") and "carriage" not in n:
                hand_bodies.add(b)
        self.hand_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] in hand_bodies and m.geom_contype[g] | m.geom_conaffinity[g]]
        self.object_body = m.body(object_body).id if object_body else None
        if self.object_body is not None:
            oj = m.body_jntadr[self.object_body]
            self.obj_qadr = m.jnt_qposadr[oj]
            self.obj_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == self.object_body and m.geom_contype[g] | m.geom_conaffinity[g]]
        self.tip_bodies = [m.body(f"{side}_{f}_fingertip").id for f in FINGERS]

    def set_wrist(self, pos, quat_wxyz):
        self.data.qpos[self.wrist_qadr:self.wrist_qadr + 3] = pos
        self.data.qpos[self.wrist_qadr + 3:self.wrist_qadr + 7] = quat_wxyz

    def wrist_guess(self, mano_trans, mano_quat_wxyz):
        Rm = R.from_quat(mano_quat_wxyz, scalar_first=True).as_matrix()
        Rw = Rm @ MANO_AXES[self.side].T
        return np.asarray(mano_trans, float), R.from_matrix(Rw).as_quat(scalar_first=True)

    def keypoints(self):
        return self.data.xpos[self.bodies].copy()

    def solve(self, target, q_init=None, obj_pose=None, iters=40, weights=None, reg=1e-3, q_prior=None,
              prior_w=0.0, contact_w=0.0, margin=0.002, squeeze=None):
        """target: (21,3) world keypoints. q_init: full qpos to start from. Returns full qpos."""
        m, d = self.model, self.data
        if q_init is not None:
            d.qpos[:] = q_init
        if obj_pose is not None and self.object_body is not None:
            d.qpos[self.obj_qadr:self.obj_qadr + 7] = obj_pose
        w = np.ones(21) if weights is None else weights
        nv = m.nv
        jacp = np.zeros((3, nv))
        for it in range(iters):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rows, res = [], []
            x = d.xpos[self.bodies]
            for k, b in enumerate(self.bodies):
                mujoco.mj_jacBody(m, d, jacp, None, b)
                rows.append(w[k] * jacp[:, self.dofs])
                res.append(w[k] * (target[k] - x[k]))
            if contact_w > 0 and self.object_body is not None:
                for gh in self.hand_geoms:
                    for go in self.obj_geoms:
                        fromto = np.zeros(6)
                        dist = mujoco.mj_geomDistance(m, d, gh, go, 0.03, fromto)
                        if dist < margin:
                            ph, po = fromto[:3], fromto[3:]
                            n = po - ph
                            nn = np.linalg.norm(n)
                            if nn < 1e-9:
                                continue
                            n = n / nn if dist >= 0 else -n / nn
                            # normal from hand point towards object surface; want hand point to move away (-n)
                            mujoco.mj_jac(m, d, jacp, None, ph, m.geom_bodyid[gh])
                            J = n @ jacp[:, self.dofs]
                            rows.append(contact_w * (-J)[None])
                            res.append(np.array([contact_w * (margin - dist)]))
            if squeeze is not None:
                # squeeze: dict finger index -> world target point for fingertip body
                for fi, (pt, sw) in squeeze.items():
                    b = self.tip_bodies[fi]
                    mujoco.mj_jacBody(m, d, jacp, None, b)
                    rows.append(sw * jacp[:, self.dofs])
                    res.append(sw * (pt - d.xpos[b]))
            J = np.vstack(rows)
            e = np.concatenate([np.atleast_1d(r) for r in res])
            H = J.T @ J + reg * np.eye(len(self.dofs))
            g = J.T @ e
            if prior_w > 0 and q_prior is not None:
                dq_p = q_prior[self.finger_qadr] - d.qpos[self.finger_qadr]
                H[6:, 6:] += prior_w * np.eye(len(self.finger_dadr))
                g[6:] += prior_w * dq_p
            dq = np.linalg.solve(H, g)
            step = np.zeros(nv)
            step[self.dofs] = dq
            mujoco.mj_integratePos(m, d.qpos, step, 1.0)
            d.qpos[self.finger_qadr] = np.clip(d.qpos[self.finger_qadr], self.lo, self.hi)
            if np.abs(dq).max() < 1e-6:
                break
        mujoco.mj_kinematics(m, d)
        return d.qpos.copy()
