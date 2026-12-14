"""Reference targets: the robot pose that reproduces the human hand of the demonstration.

For every reference frame the demonstration gives the human hand keypoints (MANO joints in the
benchmark world frame) and the object pose. The wrist is placed so that the bench's wrist
correspondence holds exactly (position = MANO wrist position, rotation = MANO wrist rotation
composed with the inverse of the correspondence axes); the finger joints are then the damped
least squares solution that puts the robot's 20 finger keypoints on the human ones.
"""

import numpy as np
from scipy.spatial.transform import Rotation

import handmap


class Reference:
    """Per-frame targets of one task, sampled on the demonstration's own 30 Hz grid."""

    def __init__(self, task, kinematics, weights=None, ring_plane_blend=0.0, ring_plane_max_m=0.015,
                 ring_radius_target=0.0, ring_radius_gain=0.0):
        self.task = task
        self.kin = kinematics
        sides = list(task.hand_sides)
        if sides != ["left"] and sides != ["right"]:
            raise ValueError(f"expected exactly one scored hand, got {sides}")
        self.side = sides[0]
        hand = task.demo.hands[self.side]
        self.time_s = np.asarray(task.demo.time_s, dtype=float)
        self.names = list(task.demo.part_order)

        axes = np.asarray(handmap.MANO_AXES_IN_WRIST_FRAME[self.side], dtype=float)
        wrist_rotation = Rotation.from_quat(np.asarray(hand.mano_quat)[:, 0], scalar_first=True)
        self.wrist_position = np.asarray(hand.mano_trans, dtype=float)
        self.wrist_pose = np.empty((len(self.time_s), 7))
        self.wrist_pose[:, :3] = self.wrist_position
        for t in range(len(self.time_s)):
            self.wrist_pose[t, 3:] = Rotation.from_matrix(
                wrist_rotation[t].as_matrix() @ axes.T).as_quat(scalar_first=True)

        # Human keypoints on the 21-point scoring order, from the demonstration's MANO joints.
        self.human_keypoints = np.asarray(hand.joints_m, dtype=float)[:, list(handmap.MANO_KEYPOINT_INDICES)]

        # Grasp aid: the ring is a torus whose symmetry axis is its local +y. Blending the distal
        # keypoint targets towards the ring's mid-plane threads the robot's longer fingers through
        # the opening instead of balancing the ring on their pads.
        part_position, part_quaternion = task.demo.part_pose(self.names[0])
        target_keypoints = np.array(self.human_keypoints, dtype=float, copy=True)
        if ring_plane_blend:
            rotation = Rotation.from_quat(part_quaternion, scalar_first=True)
            distal = [6, 7, 10, 11, 14, 15, 18, 19]  # DIP and fingertip of index..pinky
            for t in range(len(self.time_s)):
                local = rotation[t].inv().apply(target_keypoints[t, 1:] - part_position[t])
                for k in distal:
                    offset = -ring_plane_blend * local[k, 1]
                    offset = float(np.clip(offset, -ring_plane_max_m, ring_plane_max_m))
                    local[k, 1] += offset
                    if ring_radius_gain:
                        radial = local[k][[0, 2]]
                        radius = float(np.linalg.norm(radial))
                        if radius > 1e-9:
                            scale = 1.0 + ring_radius_gain * (ring_radius_target / radius - 1.0)
                            local[k][[0, 2]] = radial * np.clip(scale, 0.4, 1.0)
                target_keypoints[t, 1:] = rotation[t].apply(local) + part_position[t]

        # Finger joint targets: IK to the human finger keypoints with the wrist at the frame pose.
        weights = handmap.keypoint_weights() if weights is None else weights
        q = np.zeros(len(kinematics.qadr))
        self.finger_q = np.empty((len(self.time_s), len(q)))
        self.keypoint_error = np.empty((len(self.time_s), 21))
        for t in range(len(self.time_s)):
            kinematics.set_wrist_pose(self.wrist_pose[t])
            kinematics.set_fingers(q)
            kinematics.forward()
            q, distances = kinematics.ik(target_keypoints[t, 1:], q, weights=weights, iters=60)
            self.finger_q[t] = q
            self.keypoint_error[t, 0] = np.linalg.norm(kinematics.wrist_keypoint() - self.human_keypoints[t, 0])
            self.keypoint_error[t, 1:] = distances

        # Object reference: world pose of every part (position, wxyz quaternion) per frame.
        self.part_pose = {name: task.demo.part_pose(name) for name in self.names}

    def frame(self, time_s):
        """Fractional frame index of a time on the reference grid."""
        return np.clip(time_s / (self.time_s[1] - self.time_s[0]), 0.0, len(self.time_s) - 1.0)

    def interpolate(self, time_s):
        """Wrist pose and finger targets at an arbitrary time (linear position, slerp rotation)."""
        x = self.frame(time_s)
        i = int(np.floor(x))
        j = min(i + 1, len(self.time_s) - 1)
        a = x - i
        pose = np.empty(7)
        pose[:3] = (1 - a) * self.wrist_pose[i, :3] + a * self.wrist_pose[j, :3]
        r0 = Rotation.from_quat(self.wrist_pose[i, 3:], scalar_first=True)
        r1 = Rotation.from_quat(self.wrist_pose[j, 3:], scalar_first=True)
        pose[3:] = (r0 * Rotation.from_rotvec(a * (r0.inv() * r1).as_rotvec())).as_quat(scalar_first=True)
        fingers = (1 - a) * self.finger_q[i] + a * self.finger_q[j]
        return pose, fingers

    def object_pose(self, time_s):
        """Reference world pose (position, quaternion wxyz) of the scored part at a time."""
        x = self.frame(time_s)
        i = int(np.floor(x))
        j = min(i + 1, len(self.time_s) - 1)
        a = x - i
        position, quaternion = self.part_pose[self.names[0]]
        p = (1 - a) * position[i] + a * position[j]
        r0 = Rotation.from_quat(quaternion[i], scalar_first=True)
        r1 = Rotation.from_quat(quaternion[j], scalar_first=True)
        q = (r0 * Rotation.from_rotvec(a * (r0.inv() * r1).as_rotvec())).as_quat(scalar_first=True)
        return np.concatenate([p, q])
