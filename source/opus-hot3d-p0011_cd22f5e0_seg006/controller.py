"""Object-aware closed-loop wrist correction on top of the kinematic hand retargeting plan.

At every control tick each hand's commanded wrist pose starts from the retargeted human wrist pose and
is corrected toward a wrist pose that serves the object:

* holding phase (the human fingertips touch the object in the reference): with the grasp measured
  from observations, G = W_obs^-1 * O_obs, the wrist that would put the object on its reference pose
  is W_obj = O_ref * G^-1;
* approach phase (the hand closes in on the object): the wrist that keeps the human hand-object
  relation relative to the actual object, W_obj = O_obs * (W_ref^-1 * O_ref)^-1.

The correction W_obj * W_human^-1 is scaled by the largest fraction alpha in [0, 1] for which the hand's
forward-kinematics keypoints stay within a budget below the bench's per-frame hand-keypoint and
fingertip limits, so object tracking never spends more hand fidelity than the success rule allows.
"""

import numpy as np

from kinematics import HandModel, TIP_INDICES


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_rotate(q, v):
    return quat_mul(quat_mul(q, np.r_[0.0, v]), quat_conj(q))[1:]


def quat_to_rotvec(q):
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    s = np.linalg.norm(q[1:])
    if s < 1e-12:
        return 2.0 * q[1:]
    angle = 2.0 * np.arctan2(s, q[0])
    return q[1:] / s * angle


def rotvec_to_quat(v):
    angle = np.linalg.norm(v)
    if angle < 1e-12:
        return np.r_[1.0, 0.5 * v]
    axis = v / angle
    return np.r_[np.cos(angle / 2), np.sin(angle / 2) * axis]


def pose_mul(a, b):
    """Compose two poses (xyz + wxyz): a * b."""
    return np.r_[a[:3] + quat_rotate(a[3:], b[:3]), quat_mul(a[3:], b[3:])]


def pose_inv(a):
    q = quat_conj(a[3:])
    return np.r_[-quat_rotate(q, a[:3]), q]


def normalize(pose):
    pose = np.asarray(pose, dtype=float).copy()
    pose[3:] /= np.linalg.norm(pose[3:])
    if pose[3] < 0:
        pose[3:] = -pose[3:]
    return pose


class Reference:
    """Reference object pose, human hand keypoints and contact phases on the 30 Hz reference grid."""

    def __init__(self, task, plan_arrays, surface_points=None):
        from kinematics import reference_keypoints

        demo = task.demo
        self.time = np.asarray(demo.time_s, dtype=float)
        position, quaternion = demo.part_pose(demo.part_order[0])
        self.object = np.concatenate([position, quaternion], axis=1)
        self.keypoints = {side: reference_keypoints(demo, side) for side in ("left", "right")}
        self.wrist = {side: np.asarray(plan_arrays[f"wrist_{side}"], dtype=float) for side in ("left", "right")}
        vertices = None
        if surface_points is None:
            # Object surface from the demo's visual mesh vertices in the part frame.
            import mujoco

            model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
            geom = model.geom("target_visual")
            mesh = int(geom.dataid[0])
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            local = model.mesh_vert[start:start + count].astype(float)
            from scipy.spatial.transform import Rotation as R

            rotation = R.from_quat(model.geom_quat[geom.id], scalar_first=True).as_matrix()
            vertices = local @ rotation.T + model.geom_pos[geom.id]
            step = max(1, len(vertices) // 400)
            surface_points = vertices[::step]
        self.surface = np.asarray(surface_points, dtype=float)
        self.tip_distance = {}
        for side in ("left", "right"):
            tips = self.keypoints[side][:, [4, 8, 12, 16, 20]]
            distance = np.zeros((len(self.time), 5))
            for t in range(len(self.time)):
                world = np.array([quat_rotate(self.object[t, 3:], p) for p in self.surface[::4]]) + self.object[t, :3]
                distance[t] = np.linalg.norm(tips[t][:, None] - world[None], axis=-1).min(axis=1)
            self.tip_distance[side] = distance.mean(axis=1)

    def index(self, t):
        t = float(np.clip(t, self.time[0], self.time[-1]))
        i = int(np.searchsorted(self.time, t, side="right") - 1)
        i = min(max(i, 0), len(self.time) - 2)
        return i, (t - self.time[i]) / (self.time[i + 1] - self.time[i])

    def object_pose(self, t):
        i, f = self.index(t)
        a, b = self.object[i], self.object[i + 1]
        return normalize(np.r_[(1 - f) * a[:3] + f * b[:3], slerp(a[3:], b[3:], f)])

    def human_keypoints(self, side, t):
        i, f = self.index(t)
        return (1 - f) * self.keypoints[side][i] + f * self.keypoints[side][i + 1]

    def human_wrist(self, side, t):
        i, f = self.index(t)
        a, b = self.wrist[side][i], self.wrist[side][i + 1]
        return normalize(np.r_[(1 - f) * a[:3] + f * b[:3], slerp(a[3:], b[3:], f)])

    def contact_start(self, side, t, threshold=0.03):
        """Reference time at which the current contact run of this hand began (inf if not touching)."""
        i, _ = self.index(t)
        touching = self.tip_distance[side] <= threshold
        if not touching[i]:
            return np.inf
        while i > 0 and touching[i - 1]:
            i -= 1
        return self.time[i]

    def contact(self, side, t):
        i, f = self.index(t)
        return (1 - f) * self.tip_distance[side][i] + f * self.tip_distance[side][i + 1]


def slerp(a, b, f):
    a = np.asarray(a, dtype=float) / np.linalg.norm(a)
    b = np.asarray(b, dtype=float) / np.linalg.norm(b)
    dot = float(np.dot(a, b))
    if dot < 0:
        b, dot = -b, -dot
    if dot > 0.9995:
        out = (1 - f) * a + f * b
        return out / np.linalg.norm(out)
    angle = np.arccos(np.clip(dot, -1, 1))
    return (np.sin((1 - f) * angle) * a + np.sin(f * angle) * b) / np.sin(angle)


def interpolate_pose(a, b, f):
    return normalize(np.r_[(1 - f) * a[:3] + f * b[:3], slerp(a[3:], b[3:], f)])


class ObjectAwareController:
    """Per-episode state: smoothed corrections per hand."""

    def __init__(self, hand_model, reference, plan, *, lead_s=0.165, hold_on_m=0.03, approach_m=0.12,
                 keypoint_budget_m=0.032, tip_budget_m=0.024, smoothing=0.5, max_alpha=1.0,
                 squeeze=0.05, hold_gain=1.0, approach_gain=1.0, feedforward=False, ff_delay=0.025, pivot=False):
        self.hand = hand_model
        self.ref = reference
        self.plan = plan
        self.lead_s = lead_s
        self.hold_on_m = hold_on_m
        self.approach_m = approach_m
        self.keypoint_budget = keypoint_budget_m
        self.tip_budget = tip_budget_m
        self.smoothing = smoothing
        self.max_alpha = max_alpha
        self.squeeze = squeeze
        self.hold_gain = hold_gain
        self.approach_gain = approach_gain
        self.feedforward = feedforward
        self.pivot = pivot
        self.pivot_point = {"left": None, "right": None}
        self.ff_delay = ff_delay
        self.correction = {side: np.r_[0, 0, 0, 1.0, 0, 0, 0] for side in ("left", "right")}
        self.alpha_log = {side: [] for side in ("left", "right")}
        self.flex = {side: np.array([n.endswith(("MCP_FE", "PIP", "DIP", "IP")) for n in plan.joint_names[side]])
                     for side in ("left", "right")}

    def hand_error(self, side, wrist, fingers, t):
        """Static FK keypoint and fingertip errors of one hand against the human reference at t."""
        self.hand.set_qpos(side, wrist, fingers)
        points = self.hand.keypoints(side)
        human = self.ref.human_keypoints(side, t)
        distance = np.linalg.norm(points - human[1:], axis=1)
        keypoint = (np.linalg.norm(wrist[:3] - human[0]) + distance.sum()) / 21.0
        tip = distance[list(TIP_INDICES)].mean()
        return keypoint, tip

    def fingers(self, side, t):
        q = self.plan.sample_fingers(side, t)
        squeeze = self.squeeze[side] if isinstance(self.squeeze, dict) else self.squeeze
        if squeeze:
            q = q + squeeze * self.flex[side] * self.grip_weight(side, t)
        return np.clip(q, self.hand.finger_lo[side], self.hand.finger_hi[side])

    def grip_weight(self, side, t):
        distance = self.ref.contact(side, t)
        return float(np.clip((0.04 - distance) / 0.015, 0.0, 1.0))

    def desired_correction(self, side, t, observed_object, observed_wrist):
        """World-frame correction pose C so that C * W_human serves the object, and its phase weight."""
        human = self.ref.human_wrist(side, t)
        distance = self.ref.contact(side, t)
        if observed_object is None or observed_wrist is None:
            return None, 0.0
        if distance <= self.hold_on_m and self.primary(side, t):
            grasp = pose_mul(pose_inv(observed_wrist), observed_object)
            target = pose_mul(self.ref.object_pose(t), pose_inv(grasp))
            weight = self.hold_gain
        elif distance <= self.approach_m:
            relation = pose_mul(pose_inv(human), self.ref.object_pose(t))
            target = pose_mul(observed_object, pose_inv(relation))
            weight = self.approach_gain * float(np.clip((self.approach_m - distance) / (self.approach_m - self.hold_on_m), 0, 1))
        else:
            return None, 0.0
        # Correction in the world frame about the human wrist: C = target * human^-1.
        return pose_mul(target, pose_inv(human)), weight

    def primary(self, side, t):
        """Whether this hand carries the object: the hand that touched it first keeps the role until it lets go."""
        other = "right" if side == "left" else "left"
        if self.ref.contact(other, t) > self.hold_on_m:
            return True
        return self.ref.contact_start(side, t) <= self.ref.contact_start(other, t)

    def scaled(self, correction, alpha):
        rotvec = quat_to_rotvec(correction[3:]) * alpha
        return np.r_[correction[:3] * alpha, rotvec_to_quat(rotvec)]

    def apply_correction(self, correction, human, side=None):
        """Apply a delta pose to the human wrist: rotation about a pivot, then translation.

        Without a pivot the wrist rotates about its own origin. With `pivot`, the rotation is about the
        observed object center, so fingertips holding the object move least per degree of correction.
        """
        rotation = correction[3:]
        pivot = self.pivot_point.get(side) if (self.pivot and side is not None) else None
        if pivot is None:
            position = human[:3] + correction[:3]
        else:
            position = pivot + quat_rotate(rotation, human[:3] - pivot) + correction[:3]
        return normalize(np.r_[position, quat_mul(rotation, human[3:])])

    def wrist_command(self, side, t, observed_object, observed_wrist):
        human_now = self.ref.human_wrist(side, t)
        if self.feedforward:
            from plan import feedforward_wrist

            human_lead = feedforward_wrist(self.plan, side, t, delay=self.ff_delay)
        else:
            human_lead = self.plan.sample_wrist(side, t + self.lead_s)
        fingers_now = self.fingers(side, t)
        desired, weight = self.desired_correction(side, t, observed_object, observed_wrist)
        if desired is None:
            goal = np.r_[0, 0, 0, 1.0, 0, 0, 0]
        else:
            # Express the correction as a delta position + rotation applied to the human wrist.
            target = pose_mul(desired, human_now)
            rotation = quat_mul(target[3:], quat_conj(human_now[3:]))
            if self.pivot and observed_object is not None:
                pivot = np.asarray(observed_object[:3], dtype=float)
                self.pivot_point[side] = pivot
                residual = target[:3] - (pivot + quat_rotate(rotation, human_now[:3] - pivot))
                delta = np.r_[residual, rotation]
            else:
                self.pivot_point[side] = None
                delta = np.r_[target[:3] - human_now[:3], rotation]
            delta = self.scaled(delta, min(weight, 1.0))
            # Largest admissible fraction within the hand budget.
            low, high = 0.0, self.max_alpha
            if self._within(side, self.apply_correction(self.scaled(delta, high), human_now, side), fingers_now, t):
                low = high
            else:
                for _ in range(10):
                    middle = 0.5 * (low + high)
                    if self._within(side, self.apply_correction(self.scaled(delta, middle), human_now, side), fingers_now, t):
                        low = middle
                    else:
                        high = middle
            goal = self.scaled(delta, low)
            self.alpha_log[side].append(low)
        previous = self.correction[side]
        s = self.smoothing
        blended = np.r_[s * previous[:3] + (1 - s) * goal[:3],
                        slerp(previous[3:], goal[3:], 1 - s)]
        self.correction[side] = blended
        return self.apply_correction(blended, human_lead, side)

    def _within(self, side, wrist, fingers, t):
        keypoint, tip = self.hand_error(side, wrist, fingers, t)
        return keypoint <= self.keypoint_budget and tip <= self.tip_budget

    def targets(self, t, observed_object, observed_wrists):
        wrists, fingers = {}, {}
        for side in ("left", "right"):
            wrists[side] = self.wrist_command(side, t, observed_object, observed_wrists.get(side))
            fingers[side] = self.fingers(side, t)
        return wrists, fingers
