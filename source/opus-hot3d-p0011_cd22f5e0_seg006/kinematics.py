"""Kinematic helpers for the vw_free_sharpa_wave hands of one h2r-bench task.

Only forward kinematics of the robot's finger joints is needed: each hand's wrist is a free joint
whose world pose the pose servo tracks, so the retargeting problem is a per-frame IK of the 22 finger
joints against the mapped human hand keypoints (wrist frame + four points per finger).
"""

import json

import numpy as np

# MANO stores wrist, then index, middle, pinky, ring, thumb joints, followed by five fingertips.
# The bench's hand-keypoint reference is wrist, then thumb-to-pinky in four-keypoint order.
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)

# conf/evaluation/hands/sharpa_wave/keypoints.yaml, base to tip; the wrist frame is keypoint 0.
KEYPOINT_FINGERS = {
    "thumb": ["{side}_thumb_MC", "{side}_thumb_PP", "{side}_thumb_DP", "{side}_thumb_fingertip"],
    "index": ["{side}_index_PP", "{side}_index_MP", "{side}_index_DP", "{side}_index_fingertip"],
    "middle": ["{side}_middle_PP", "{side}_middle_MP", "{side}_middle_DP", "{side}_middle_fingertip"],
    "ring": ["{side}_ring_PP", "{side}_ring_MP", "{side}_ring_DP", "{side}_ring_fingertip"],
    "pinky": ["{side}_pinky_PP", "{side}_pinky_MP", "{side}_pinky_DP", "{side}_pinky_fingertip"],
}

# conf/evaluation/hands/sharpa_wave/correspondence.yaml: MANO wrist axes expressed in the wrist frame.
MANO_AXES_IN_WRIST = {
    "right": np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]], dtype=float),
    "left": np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=float),
}

FINGERS = ("thumb", "index", "middle", "ring", "pinky")


class HandModel:
    """MuJoCo kinematics of one task's robot: keypoint bodies, finger joints and their ranges."""

    def __init__(self, scene_xml):
        import mujoco

        self.mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.data = mujoco.MjData(self.model)
        model = self.model

        self.keypoint_bodies = {}
        self.finger_qpos = {}
        self.finger_lo = {}
        self.finger_hi = {}
        self.finger_names = {}
        self.wrist_qpos = {}
        for side in ("left", "right"):
            names = [pattern.format(side=side) for finger in FINGERS for pattern in KEYPOINT_FINGERS[finger]]
            self.keypoint_bodies[side] = [int(model.body(name).id) for name in names]
            qpos, lo, hi, joints = [], [], [], []
            for j in range(model.njnt):
                name = model.joint(j).name
                if name.startswith(side + "_") and name != side + "_wrist_joint":
                    qpos.append(int(model.jnt_qposadr[j]))
                    lo.append(float(model.jnt_range[j, 0]))
                    hi.append(float(model.jnt_range[j, 1]))
                    joints.append(name)
            self.finger_qpos[side] = np.array(qpos)
            self.finger_lo[side], self.finger_hi[side] = np.array(lo), np.array(hi)
            self.finger_names[side] = joints
            self.wrist_qpos[side] = int(model.joint(side + "_wrist_joint").qposadr[0])

        # Finger bodies used by the contact metrics (kept for diagnostics in the release).
        self.tip_bodies = {side: [self.keypoint_bodies[side][4 * k + 3] for k in range(5)]
                           for side in ("left", "right")}

    def set_qpos(self, side, wrist_pose, finger_q):
        """Place one hand at a world wrist pose (xyz + wxyz) with its finger joints."""
        start = self.wrist_qpos[side]
        self.data.qpos[start:start + 3] = wrist_pose[:3]
        self.data.qpos[start + 3:start + 7] = wrist_pose[3:]
        self.data.qpos[self.finger_qpos[side]] = finger_q

    def keypoints(self, side):
        """World positions (20, 3) of the hand's finger keypoints at the current qpos."""
        mujoco = self.mujoco
        mujoco.mj_kinematics(self.model, self.data)
        return np.array([self.data.xpos[b] for b in self.keypoint_bodies[side]])

    def wrist_position(self, side):
        return self.data.qpos[self.wrist_qpos[side]:self.wrist_qpos[side] + 3].copy()

    def tip_positions(self, side):
        mujoco = self.mujoco
        mujoco.mj_kinematics(self.model, self.data)
        return np.array([self.data.xpos[b] for b in self.tip_bodies[side]])


def wrist_pose_from_mano(position, quaternion_wxyz, side):
    """The robot wrist frame that corresponds to a MANO wrist pose (xyz + wxyz)."""
    from scipy.spatial.transform import Rotation as R

    rotation = R.from_quat(np.asarray(quaternion_wxyz, dtype=float), scalar_first=True).as_matrix()
    mapped = rotation @ MANO_AXES_IN_WRIST[side].T
    quat = R.from_matrix(mapped).as_quat(scalar_first=True)
    if quat[0] < 0:
        quat = -quat
    return np.concatenate([np.asarray(position, dtype=float), quat])


def reference_keypoints(demo, side):
    """The bench's (T, 21, 3) hand-keypoint reference of one hand, from the demo's MANO joints."""
    joints = np.asarray(demo.hands[side].joints_m, dtype=float)
    return joints[:, list(MANO_KEYPOINT_INDICES)]


def reference_wrist_poses(demo, side):
    """World wrist-frame targets (T, 7) from the demo's MANO wrist translation and rotation."""
    arrays = demo.arrays
    trans = np.asarray(arrays[f"{side}_mano_trans"], dtype=float)
    quat = np.asarray(arrays[f"{side}_mano_quat"], dtype=float)[:, 0]
    return np.stack([wrist_pose_from_mano(p, q, side) for p, q in zip(trans, quat)])


TIP_INDICES = (3, 7, 11, 15, 19)


class IKSolver:
    """Bounded least-squares IK of one hand's finger joints against 20 target keypoints.

    Warm started from the previous frame; a frame whose residual stays above the thresholds of the
    joint success rule is retried from perturbed starts, keeping the closest-to-warm best solution.
    """

    def __init__(self, hand_model, side, *, restarts=3, seed=0):
        self.hand = hand_model
        self.side = side
        self.qpos = hand_model.finger_qpos[side]
        self.lo = hand_model.finger_lo[side]
        self.hi = hand_model.finger_hi[side]
        self.restarts = restarts
        self.rng = np.random.default_rng(seed)

    def _residual(self, q):
        self.hand.data.qpos[self.qpos] = q
        return (self.hand.keypoints(self.side) - self.target).ravel()

    def _solve_once(self, q0, max_nfev=300):
        from scipy.optimize import least_squares

        solution = least_squares(self._residual, q0, bounds=(self.lo, self.hi), max_nfev=max_nfev,
                                 xtol=1e-10, ftol=1e-10, gtol=1e-10)
        return solution.x

    def _cost(self, q):
        residual = self._residual(q).reshape(-1, 3)
        distance = np.linalg.norm(residual, axis=1)
        # Above the joint success thresholds the frame fails, so keep searching; below them prefer the
        # solution closest to the warm start, which keeps the trajectory continuous.
        return (max(distance.mean() / 0.025, distance[list(TIP_INDICES)].mean() / 0.020),
                float(np.linalg.norm(q - self.q_start)))

    def solve(self, target, q0):
        self.target = np.asarray(target, dtype=float)
        q_start = np.clip(np.asarray(q0, dtype=float).copy(), self.lo, self.hi)
        self.q_start = q_start
        best = self._solve_once(q_start)
        if self._cost(best)[0] > 1.0:
            for _ in range(self.restarts):
                guess = np.clip(q_start + self.rng.uniform(-0.6, 0.6, len(q_start)), self.lo, self.hi)
                candidate = self._solve_once(guess)
                if self._cost(candidate) < self._cost(best):
                    best = candidate
        return best
