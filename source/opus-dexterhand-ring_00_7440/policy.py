"""Control policy: human reference -> robot joint targets, with closed-loop correction.

The reference gives the wrist world pose and the finger joint angles that reproduce the human
hand. The policy commands those joint targets and corrects them with the measured robot state:

* finger joints: proportional correction of the measured joint error, removing the servo sag
  that the gravity-loaded ring causes;
* wrist pose: proportional correction of the measured wrist pose error;
* optional: a correction on the wrist pose that drives the held object towards its reference.
"""

import numpy as np
from scipy.spatial.transform import Rotation

import handmap
from kinematics import HandKinematics
from reference import Reference


class JointLayout:
    """Column layout of `robot_q` and `joint_targets` (a pose joint takes seven columns)."""

    def __init__(self, joint_names, joint_controls):
        self.names = list(joint_names)
        self.controls = {name: control for name, control in zip(joint_names, joint_controls)}
        self.columns = {}
        column = 0
        for name in self.names:
            width = 7 if self.controls[name] == "pose" else 1
            self.columns[name] = slice(column, column + width)
            column += width
        self.width = column

    def get(self, values, name):
        return np.asarray(values[self.columns[name]], dtype=float)


class Policy:
    def __init__(self, task, params=None):
        self.task = task
        self.params = dict(
            finger_gain=0.6,           # feedback gain on the finger joint error
            finger_gain_max=0.35,      # clip of the finger correction (rad)
            wrist_gain=0.4,            # feedback gain on the wrist position error
            wrist_gain_max=0.02,       # clip of the wrist position correction (m)
            wrist_rotation_gain=0.4,   # feedback gain on the wrist orientation error
            object_position_gain=0.0,  # drives the object towards its reference position
            object_position_max=0.04,
            object_rotation_gain=0.0,  # drives the object towards its reference orientation
            object_rotation_max=0.4,
            lead_s=0.0,                # how far the reference is ahead of the measured state
            finger_bias=0.0,           # extra flexion (rad) added to distal finger joints
            finger_bias_joints="",     # comma-separated joint-name suffixes that receive the bias
            parking_offset=(0.0, -0.9, 0.0),
            ring_plane_blend=0.0,      # threads the distal keypoints through the ring's mid-plane
            ring_plane_max_m=0.015,    # cap of that axial move per keypoint (m)
            ring_radius_target=0.0,    # target distance of distal keypoints from the ring axis (m)
            ring_radius_gain=0.0,      # blend towards that radius
        )
        if params:
            unknown = set(params) - set(self.params)
            if unknown:
                raise ValueError(f"unknown policy parameters: {sorted(unknown)}")
            self.params.update(params)
        self.kin = None
        self.reference = None
        self.layout = None
        self.side = None
        self.other = None
        self.object_body = None
        self.object_position = np.zeros(3)   # last observed object position (diagnostics)
        self.object_pose = None

    # -- setup -------------------------------------------------------------------------------
    def build(self, hello):
        side = self.task.hand_sides[0]
        self.side = side
        self.other = "right" if side == "left" else "left"
        hands = self.task.robot.semantics["hands"]
        self.kin = HandKinematics(self.task.scene_xml, hands[side], handmap.KEYPOINT_BODIES, side)
        self.reference = Reference(self.task, self.kin,
                                   ring_plane_blend=float(self.params.get("ring_plane_blend", 0.0)),
                                   ring_plane_max_m=float(self.params.get("ring_plane_max_m", 0.015)),
                                   ring_radius_target=float(self.params.get("ring_radius_target", 0.0)),
                                   ring_radius_gain=float(self.params.get("ring_radius_gain", 0.0)))
        self.layout = JointLayout(hello["joint_names"], hello["joint_controls"])
        self.wrist_joint = hands[side]["arm"]["joints"][0]
        self.bias = self._finger_bias()
        self.other_wrist_joint = hands[self.other]["arm"]["joints"][0]
        parts = hello["object"]["parts"]  # part name -> MJCF body name
        self.object_body = parts[sorted(parts)[0]]
        # The unused hand is parked above the table, away from the object, and held still.
        pose = np.array(self.reference.wrist_pose[0], dtype=float)
        pose[:3] += np.asarray(self.params["parking_offset"], dtype=float)
        self.parking_pose = pose

    def _finger_bias(self):
        bias = np.zeros(len(self.kin.finger_joints))
        amount = float(self.params["finger_bias"])
        if not amount:
            return bias
        suffixes = [s for s in str(self.params["finger_bias_joints"]).split(",") if s]
        for i, name in enumerate(self.kin.finger_joints):
            if any(name.endswith(suffix) for suffix in suffixes):
                bias[i] = amount
        return bias

    def initial_values(self):
        values = np.zeros(self.layout.width)
        self.layout.columns  # noqa: B018  (keeps the layout warm for readability)
        values[self.layout.columns[self.wrist_joint]] = self.reference.wrist_pose[0]
        for name, value in zip(self.kin.finger_joints, self.reference.finger_q[0] + self.bias):
            values[self.layout.columns[name]] = float(value)
        values[self.layout.columns[self.other_wrist_joint]] = self.parking_pose
        return values

    def to_message(self, values):
        message = {}
        for name in self.layout.names:
            columns = self.layout.columns[name]
            if self.layout.controls[name] == "pose":
                pose = np.asarray(values[columns], dtype=float)
                quaternion = pose[3:] / np.linalg.norm(pose[3:])
                message[name] = [float(x) for x in np.concatenate([pose[:3], quaternion])]
            else:
                message[name] = float(values[columns][0])
        return message

    # -- per-tick targets --------------------------------------------------------------------
    def _object_pose(self, frame):
        state = frame.get("bodies", {}).get(self.object_body)
        if state is None:
            return None
        return np.asarray(state[:7], dtype=float)

    def targets(self, frame, hello):
        values = np.zeros(self.layout.width)
        dt = hello["dt_s"]
        time_s = frame["tick"] * dt
        reference_time = time_s + self.params["lead_s"]
        pose, fingers = self.reference.interpolate(reference_time)
        measured = np.asarray(frame["robot_q"], dtype=float)

        # Wrist: measured pose feedback, then the object correction.
        wrist_measured = self.layout.get(measured, self.wrist_joint)
        correction = self.params["wrist_gain"] * (pose[:3] - wrist_measured[:3])
        pose[:3] += np.clip(correction, -self.params["wrist_gain_max"], self.params["wrist_gain_max"])
        if self.params["wrist_rotation_gain"]:
            r_measured = Rotation.from_quat(wrist_measured[3:7], scalar_first=True)
            r_target = Rotation.from_quat(pose[3:], scalar_first=True)
            error = (r_target * r_measured.inv()).as_rotvec()
            pose[3:] = (Rotation.from_rotvec(self.params["wrist_rotation_gain"] * error) * r_target
                        ).as_quat(scalar_first=True)

        object_pose = self._object_pose(frame)
        if object_pose is not None:
            self.object_pose = object_pose
        if object_pose is not None and (self.params["object_position_gain"] or self.params["object_rotation_gain"]):
            reference_object = self.reference.object_pose(reference_time)
            if self.params["object_position_gain"]:
                delta = self.params["object_position_gain"] * (reference_object[:3] - object_pose[:3])
                pose[:3] += np.clip(delta, -self.params["object_position_max"], self.params["object_position_max"])
            if self.params["object_rotation_gain"]:
                error = (Rotation.from_quat(reference_object[3:], scalar_first=True)
                         * Rotation.from_quat(object_pose[3:], scalar_first=True).inv()).as_rotvec()
                angle = float(np.linalg.norm(error))
                if angle > self.params["object_rotation_max"]:
                    error = error * (self.params["object_rotation_max"] / angle)
                r_wrist = Rotation.from_quat(pose[3:], scalar_first=True)
                pose[3:] = (Rotation.from_rotvec(self.params["object_rotation_gain"] * error) * r_wrist
                            ).as_quat(scalar_first=True)

        values[self.layout.columns[self.wrist_joint]] = pose
        fingers = fingers + self.bias

        # Fingers: reference joints plus a correction of the measured joint error.
        finger_measured = np.array([self.layout.get(measured, name)[0] for name in self.kin.finger_joints])
        correction = self.params["finger_gain"] * (fingers - finger_measured)
        correction = np.clip(correction, -self.params["finger_gain_max"], self.params["finger_gain_max"])
        for name, value in zip(self.kin.finger_joints, fingers + correction):
            values[self.layout.columns[name]] = float(value)

        values[self.layout.columns[self.other_wrist_joint]] = self.parking_pose
        return self.to_message(values)

    # -- diagnostics -------------------------------------------------------------------------
    def enable_diagnostics(self, surface_points=None, path=None):
        """Record per scored frame how far the actual hand and object are from the reference."""
        self.diagnostics_enabled = True
        self.diagnostics = {}
        self.surface_points = surface_points
        self.diagnostics_path = path

    def observe(self, frames, hello):
        if not getattr(self, "diagnostics_enabled", False):
            return
        stride = max(int(round(1.0 / (30.0 * hello["dt_s"]))), 1)
        for frame in frames["episodes"]:
            if frame["done"] or frame["tick"] % stride:
                continue
            measured = np.asarray(frame["robot_q"], dtype=float)
            record = self.diagnostics.setdefault(frame["episode_id"], [])
            wrist = self.layout.get(measured, self.wrist_joint)
            self.kin.set_wrist_pose(wrist)
            fingers = np.array([self.layout.get(measured, name)[0] for name in self.kin.finger_joints])
            keypoints = self.kin.keypoints(fingers)
            time_s = frame["tick"] * hello["dt_s"]
            reference_index = min(int(round(time_s * 30.0)), len(self.reference.time_s) - 1)
            human = self.reference.human_keypoints[reference_index]
            distance = np.linalg.norm(keypoints - human, axis=-1)
            row = {"tick": frame["tick"], "keypoint": float(distance.mean()),
                   "fingertip": float(distance[list(handmap.FINGERTIP_INDICES)].mean()),
                   "object_surface": np.nan, "object_orientation": np.nan, "object_position": np.nan}
            object_pose = self._object_pose(frame)
            if object_pose is not None:
                reference_object = self.reference.object_pose(time_s)
                row["object_position"] = float(np.linalg.norm(object_pose[:3] - reference_object[:3]))
                row["object_orientation"] = float(np.degrees(
                    (Rotation.from_quat(reference_object[3:], scalar_first=True)
                     * Rotation.from_quat(object_pose[3:], scalar_first=True).inv()).magnitude()))
                if self.surface_points is not None:
                    points = self.surface_points
                    actual = Rotation.from_quat(object_pose[3:], scalar_first=True).apply(points) + object_pose[:3]
                    target = Rotation.from_quat(reference_object[3:], scalar_first=True).apply(points) + reference_object[:3]
                    row["object_surface"] = float(np.linalg.norm(actual - target, axis=-1).mean())
            record.append(row)

    def finish(self, frames, hello):
        if not getattr(self, "diagnostics_enabled", False) or not self.diagnostics_path:
            return
        seeds = {frame["episode_id"]: frame["seed"] for frame in frames["episodes"]}
        arrays = {}
        for episode, rows in self.diagnostics.items():
            seed = seeds.get(episode)
            for key in ("tick", "keypoint", "fingertip", "object_surface", "object_orientation", "object_position"):
                arrays[f"seed-{seed}/{key}"] = np.array([row[key] for row in rows], dtype=float)
            if rows:
                arrays[f"seed-{seed}/time_s"] = np.array([row["tick"] * hello["dt_s"] for row in rows])
        np.savez_compressed(self.diagnostics_path, **arrays)

    # -- protocol hooks ----------------------------------------------------------------------
    def setup(self, hello):
        self.build(hello)
        initial = self.to_message(self.initial_values())
        return {"initial": {episode["episode_id"]: dict(initial) for episode in hello["episodes"]},
                "bodies": [self.object_body]}
