"""Kinematic retargeting of a MANO human-hand reference onto the Sharpa Wave hand.

The evaluation compares, at every recorded frame and for every participating hand, the world positions of 21 robot
keypoints (the wrist measurement frame, then four joint origins per finger from the base to the tip) with 21 MANO
joints of the human reference, in thumb-to-pinky order.  This module therefore solves exactly that correspondence:

* the wrist measurement frame takes the MANO wrist pose rotated by the bench's fixed axis correspondence, and
* the 22 finger joints are solved with a damped Gauss-Newton iteration on MuJoCo forward kinematics so the 20
  finger keypoint origins of the robot body frame coincide with the corresponding MANO joints, warm started frame
  to frame and always inside the joint limits.

The result is a per-frame target table: a world wrist pose (7) and 22 finger joint angles per hand.
"""

from __future__ import annotations

import numpy as np

# MANO stores wrist, then index, middle, pinky, ring, thumb joints, followed by the five fingertips.
# This is the bench's reordering into wrist, thumb, index, middle, ring, pinky (h2r_bench.evaluation.specification).
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)
TIP_ROWS = (3, 7, 11, 15, 19)
SIDES = ("left", "right")

FINGER_JOINTS = ("thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP",
                 "index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP",
                 "middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP",
                 "ring_MCP_FE", "ring_MCP_AA", "ring_PIP", "ring_DIP",
                 "pinky_CMC", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP")

# conf/evaluation/hands/sharpa_wave/correspondence.yaml: columns are the MANO x, y, z axes in the wrist frame.
MANO_AXES_IN_WRIST = {
    "right": np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]),
    "left": np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]]),
}


def keypoint_bodies(side: str) -> list[str]:
    """The 20 finger keypoint bodies of one hand, in the order the metric compares them."""
    out = []
    for finger in ("thumb", "index", "middle", "ring", "pinky"):
        names = ("MC", "PP", "DP", "fingertip") if finger == "thumb" else ("PP", "MP", "DP", "fingertip")
        out += [f"{side}_{finger}_{name}" for name in names]
    return out


def quat_to_matrix(q):
    w, x, y, z = np.asarray(q, dtype=float)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def matrix_to_quat(m):
    m = np.asarray(m, dtype=float)
    trace = np.trace(m)
    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    return q / np.linalg.norm(q)


def wrist_pose_from_mano(position, wrist_quaternion, side):
    """World pose of the robot wrist measurement frame for one MANO wrist pose."""
    rotation = quat_to_matrix(wrist_quaternion) @ MANO_AXES_IN_WRIST[side].T
    return np.concatenate([np.asarray(position, dtype=float), matrix_to_quat(rotation)])


class HandKinematics:
    """Forward kinematics and Jacobians of one hand inside the assembled task model."""

    def __init__(self, model, side):
        import mujoco

        self.mujoco = mujoco
        self.model = model
        self.data = mujoco.MjData(model)
        self.side = side
        self.wrist_body = model.body(f"{side}_hand_C_MC").id
        self.wrist_joint = model.joint(f"{side}_wrist_joint").id
        self.finger_joints = [model.joint(f"{side}_{name}").id for name in FINGER_JOINTS]
        self.finger_dofs = np.array([model.jnt_dofadr[j] for j in self.finger_joints])
        self.finger_qadr = np.array([int(model.joint(j).qposadr[0]) for j in self.finger_joints])
        self.wrist_qadr = int(model.joint(self.wrist_joint).qposadr[0])
        self.bodies = np.array([model.body(name).id for name in keypoint_bodies(side)])
        self.lo = np.array([model.jnt_range[j][0] for j in self.finger_joints])
        self.hi = np.array([model.jnt_range[j][1] for j in self.finger_joints])
        self.nv = model.nv
        self.groups = self._collision_groups(model, side)

    @staticmethod
    def _collision_groups(model, side):
        """Collision points of the hand grouped into the palm and the five fingers, in their body frames."""
        import mujoco

        wrist = model.body(f"{side}_hand_C_MC").id
        bones = []
        for body in range(model.nbody):
            parent = body
            while parent and parent != wrist:
                parent = int(model.body_parentid[parent])
            if parent == wrist:
                bones.append(body)
        groups = {finger: [] for finger in ("thumb", "index", "middle", "ring", "pinky")}
        groups["palm"] = []
        for body in bones:
            name = model.body(body).name or ""
            owner = "palm"
            for finger in groups:
                if finger != "palm" and f"_{finger}_" in name:
                    owner = finger
                    break
            points = body_surface_local(model, body)
            if len(points):
                groups[owner].append((body, points))
        del mujoco
        return groups

    def lowest_points(self, wrist_pose, q):
        """Lowest world z of the palm and of each finger's collision geometry."""
        data = self._state(wrist_pose, q)
        out = {}
        for name, entries in self.groups.items():
            lowest = np.inf
            for body, local in entries:
                rotation = data.xmat[body].reshape(3, 3)
                world = local @ rotation.T + data.xpos[body]
                lowest = min(lowest, float(world[:, 2].min()))
            out[name] = lowest
        return out

    def _state(self, wrist_pose, q):
        data = self.data
        data.qpos[self.wrist_qadr:self.wrist_qadr + 7] = wrist_pose
        data.qpos[self.finger_qadr] = q
        self.mujoco.mj_kinematics(self.model, data)
        self.mujoco.mj_comPos(self.model, data)
        return data

    def keypoints(self, wrist_pose, q):
        return self._state(wrist_pose, q).xpos[self.bodies].copy()

    def jacobian(self, wrist_pose, q):
        data = self._state(wrist_pose, q)
        jacp, jacr = np.zeros((3, self.nv)), np.zeros((3, self.nv))
        columns = []
        for body in self.bodies:
            self.mujoco.mj_jac(self.model, data, jacp, jacr, data.xpos[body], body)
            columns.append(jacp[:, self.finger_dofs].copy())
        return np.stack(columns)


def solve_frame(kin, wrist_pose, targets, q0, weights, iterations=30):
    """Damped Gauss-Newton with backtracking and joint limits; returns (q, weighted cost)."""
    q = np.clip(np.asarray(q0, dtype=float), kin.lo, kin.hi)
    weight = np.repeat(weights, 3)
    lam = 1e-2
    for _ in range(iterations):
        residual = (kin.keypoints(wrist_pose, q) - targets).reshape(-1)
        cost = float(np.sum(weight * residual ** 2))
        jacobian = kin.jacobian(wrist_pose, q).reshape(-1, len(q))
        weighted = jacobian * weight[:, None]
        step = -np.linalg.solve(weighted.T @ jacobian + lam * np.eye(len(q)), weighted.T @ residual)
        for _ in range(6):
            trial_q = np.clip(q + step, kin.lo, kin.hi)
            trial = kin.keypoints(wrist_pose, trial_q)
            trial_cost = float(np.sum(weight * (trial - targets).reshape(-1) ** 2))
            if trial_cost < cost:
                q = trial_q
                lam = max(lam * 0.4, 1e-6)
                break
            lam *= 5.0
        else:
            break
    return q, cost


SURFACE_GEOM_TYPES = None


def body_surface_local(model, body_id):
    """Local points of the colliding surface of one body (mesh/primitive geoms), in the body frame."""
    import mujoco

    points = []
    for geom in range(model.ngeom):
        if int(model.geom_bodyid[geom]) != body_id:
            continue
        if model.geom_contype[geom] == 0 and model.geom_conaffinity[geom] == 0:
            continue
        kind = int(model.geom_type[geom])
        if kind == int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh = int(model.geom_dataid[geom])
            start = int(model.mesh_vertadr[mesh])
            count = int(model.mesh_vertnum[mesh])
            local = np.array(model.mesh_vert[start:start + count], dtype=float)
        elif kind == int(mujoco.mjtGeom.mjGEOM_BOX):
            half = np.array(model.geom_size[geom], dtype=float)
            signs = np.array([[sx, sy, sz] for sx in (-1, 0, 1) for sy in (-1, 0, 1) for sz in (-1, 0, 1)],
                             dtype=float)
            local = signs * half
        else:
            local = np.zeros((1, 3))
        rotation = quat_to_matrix(model.geom_quat[geom])
        points.append(local @ rotation.T + np.array(model.geom_pos[geom], dtype=float))
    if not points:
        return np.zeros((1, 3))
    return np.vstack(points)


def colliding_geoms(model, body_id):
    return [geom for geom in range(model.ngeom)
            if int(model.geom_bodyid[geom]) == body_id
            and (model.geom_contype[geom] or model.geom_conaffinity[geom])]


def body_geom_index(model, body_id):
    """Colliding geoms of every hand body grouped by the body that carries them."""
    return {body_id: colliding_geoms(model, body_id)}


def object_surface_points(model, body_id):
    """Local points of the colliding surface of one object body, from its mesh/primitive geoms."""
    import mujoco

    points = []
    for geom in range(model.ngeom):
        if int(model.geom_bodyid[geom]) != body_id:
            continue
        if model.geom_contype[geom] == 0 and model.geom_conaffinity[geom] == 0:
            continue  # a visual-only geom
        kind = int(model.geom_type[geom])
        if kind == int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh = int(model.geom_dataid[geom])
            start = int(model.mesh_vertadr[mesh])
            count = int(model.mesh_vertnum[mesh])
            local = np.array(model.mesh_vert[start:start + count], dtype=float)
        elif kind == int(mujoco.mjtGeom.mjGEOM_BOX):
            half = np.array(model.geom_size[geom], dtype=float)
            signs = np.array([[sx, sy, sz] for sx in (-1, 0, 1) for sy in (-1, 0, 1) for sz in (-1, 0, 1)],
                             dtype=float)
            local = signs * half
        else:
            local = np.zeros((1, 3))
        rotation = quat_to_matrix(model.geom_quat[geom])
        points.append(local @ rotation.T + np.array(model.geom_pos[geom], dtype=float))
    if not points:
        return np.zeros((1, 3))
    return np.vstack(points)


def hand_geoms(model, side):
    """Colliding geoms of one hand, in model order."""
    wrist = model.body(f"{side}_hand_C_MC").id
    out = []
    for body in range(model.nbody):
        parent = body
        while parent and parent != wrist:
            parent = int(model.body_parentid[parent])
        if parent == wrist or body == wrist:
            out += colliding_geoms(model, body)
    return out


def clearance_to_object(model, data, geoms, target_geoms, limit=0.05):
    """Smallest distance and the direction away from the object surface, for one set of hand geoms."""
    import mujoco

    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    best = (np.inf, np.zeros(3))
    fromto = np.zeros(6)
    for geom in geoms:
        for other in target_geoms:
            distance = float(mujoco.mj_geomDistance(model, data, geom, other, limit, fromto))
            if distance < best[0]:
                direction = fromto[0:3] - fromto[3:6]
                norm = float(np.linalg.norm(direction))
                best = (distance, direction / norm if norm > 1e-9 else np.zeros(3))
    return best


def finger_geoms(model, side):
    """Colliding geoms of each finger of one hand."""
    import mujoco

    wrist = model.body(f"{side}_hand_C_MC").id
    groups = {finger: [] for finger in ("thumb", "index", "middle", "ring", "pinky")}
    for body in range(model.nbody):
        parent = body
        while parent and parent != wrist:
            parent = int(model.body_parentid[parent])
        if parent != wrist:
            continue
        name = model.body(body).name or ""
        for finger in groups:
            if f"_{finger}_" in name:
                groups[finger] += colliding_geoms(model, body)
                break
    del mujoco
    return groups


def set_object_pose(model, data, object_name, pose7):
    joint = model.joint(f"object_{object_name}_free")
    address = int(joint.qposadr[0])
    data.qpos[address:address + 7] = pose7


def finger_clearance(model, data, geoms, target_geoms):
    """Signed distance and outward direction from one finger to the object surface (negative = penetration)."""
    import mujoco

    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    best = (np.inf, np.zeros(3), np.zeros(3))
    fromto = np.zeros(6)
    for geom in geoms:
        for other in target_geoms:
            distance = float(mujoco.mj_geomDistance(model, data, geom, other, 0.05, fromto))
            if distance < best[0]:
                best = (distance, fromto[0:3].copy(), fromto[3:6].copy())
    return best


def table_top_z(task):
    """Height of the top face of the task's table."""
    table = (task.demo.scene.get("environment") or {}).get("table") or {}
    position = table.get("pos_m")
    size = table.get("size_m")
    if position is None or size is None:
        return None
    return float(position[2] + size[2])


def build_plan(task, *, tip_weight=1.5, frames=None, table_clearance_m=0.003, grasp_penetration_m=0.0015,
               grasp_gap_m=0.002, static_clearance_m=0.004, push_static=False, contact_radius_m=0.010, grasp_iterations=3, clearance_smoothing=5):
    """Per-frame wrist poses and finger joints for every hand the task scores.

    Steps:

    1. solve the MANO keypoint correspondence frame by frame (damped Gauss-Newton on MuJoCo kinematics);
    2. table clearance: a wrist whose palm or a finger presses into the table drags on it, because the pose and
       finger servos keep pushing while sliding, so the hand is lifted until its own collision geometry clears the
       table by `table_clearance_m` (finger clearance is taken on the fingertip targets, the palm on the wrist);
    3. grasp shaping on the manipulated object: each fingertip that the human hand touches is brought to a measured
       penetration `grasp_penetration_m` of the object's collision geometry (MuJoCo geom distance), because replaying
       the human hand puts robot fingertips a centimetre away from the human ones and either misses the object or
       squeezes it out of the pinch; fingertips that do not hold it keep `grasp_gap_m` clearance.

    Returns a dict with `time_s`, `<side>_wrist` (T, 7), `<side>_fingers` (T, 22), `frames`, `sides` and
    per-hand diagnostics (kinematic keypoint and fingertip errors, lifts and object clearances).
    """
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    demo = task.demo
    count = len(demo.time_s)
    if frames is not None:
        count = min(count, int(frames))
    weights = np.ones(20)
    weights[list(TIP_ROWS)] = tip_weight
    plan = {"time_s": np.asarray(demo.time_s[:count], dtype=float), "frames": count,
            "sides": list(task.hand_sides)}
    diagnostics = {}
    kinematics, solutions = {}, {}
    for side in task.hand_sides:
        kin = HandKinematics(model, side)
        kinematics[side] = kin
        targets = demo.hands[side].joints_m[:, list(MANO_KEYPOINT_INDICES), :][:count]
        quats = demo.hands[side].mano_quat[:, 0, :][:count]
        q = np.clip(np.zeros(len(kin.lo)), kin.lo, kin.hi)
        wrist, fingers = [], []
        for i in range(count):
            pose = wrist_pose_from_mano(targets[i, 0], quats[i], side)
            q, _ = solve_frame(kin, pose, targets[i, 1:], q, weights)
            wrist.append(pose)
            fingers.append(q.copy())
        solutions[side] = (np.array(wrist), np.array(fingers), targets)

    # (2) Table clearance, measured on the hand's own collision geometry.
    top = table_top_z(task)
    if top is not None and table_clearance_m is not None:
        limit = top + table_clearance_m
        for side in task.hand_sides:
            kin = kinematics[side]
            wrist, fingers, targets = solutions[side]
            palm = np.zeros(count)
            per_finger = np.zeros((count, 5))
            for i in range(count):
                lowest = kin.lowest_points(wrist[i], fingers[i])
                palm[i] = max(0.0, limit - lowest["palm"])
                for k, finger in enumerate(("thumb", "index", "middle", "ring", "pinky")):
                    per_finger[i, k] = max(0.0, limit - (lowest[finger] + palm[i]))
            if clearance_smoothing and count > clearance_smoothing:
                kernel = np.ones(clearance_smoothing) / clearance_smoothing

                def smooth(values):
                    return np.convolve(np.pad(values, clearance_smoothing // 2, mode="edge"), kernel,
                                       mode="valid")[:count]

                palm = smooth(palm)
                per_finger = np.stack([smooth(per_finger[:, k]) for k in range(5)], axis=1)
            wrist = wrist.copy()
            wrist[:, 2] += palm
            adjusted = targets.copy()
            for i in range(count):
                for k, rows in enumerate(((2, 3), (6, 7), (10, 11), (14, 15), (18, 19))):
                    adjusted[i, 1 + rows[0]] += per_finger[i, k]
                    adjusted[i, 1 + rows[1]] += per_finger[i, k]
            q = np.clip(np.zeros(len(kin.lo)), kin.lo, kin.hi)
            solved = []
            for i in range(count):
                q, _ = solve_frame(kin, wrist[i], adjusted[i, 1:], q, weights)
                solved.append(q.copy())
            solutions[side] = (wrist, np.array(solved), targets)
            diagnostics[f"{side}_palm_lift_cm"] = 100 * palm
            diagnostics[f"{side}_finger_lift_cm"] = 100 * per_finger

    # (2b) Static-object avoidance: an object whose reference does not move must not be pushed, and a hand replaying
    #      a human grasp of it cannot hold a rigid object it is a centimetre away from -- it only slides it along the
    #      table.  Such a hand is moved away from that object until its own geometry clears it.
    references = {name: demo.part_pose(name) for name in demo.part_order}
    moving = {}
    for name, (position, quaternion) in references.items():
        span = float(np.linalg.norm(position - position[0], axis=1).max())
        aligned = float(np.abs((quaternion * quaternion[0]).sum(axis=1)).min())
        moving[name] = bool(span > 0.02 or aligned < 0.999)
    if static_clearance_m is not None and push_static:
        scratch = mujoco.MjModel.from_xml_path(str(task.scene_xml))
        state = mujoco.MjData(scratch)
        object_geoms = {name: colliding_geoms(scratch, scratch.body(f"object_{name}").id)
                        for name in demo.part_order}
        hands_all = {side: hand_geoms(scratch, side) for side in task.hand_sides}
        for side in task.hand_sides:
            kin = kinematics[side]
            wrist, fingers, targets = solutions[side]
            wrist = wrist.copy()
            push = np.zeros((count, 3))
            for i in range(count):
                state.qpos[:] = scratch.qpos0
                for name in demo.part_order:
                    position, quaternion = references[name]
                    set_object_pose(scratch, state, name,
                                    np.concatenate([position[i], quaternion[i] / np.linalg.norm(quaternion[i])]))
                state.qpos[kin.wrist_qadr:kin.wrist_qadr + 7] = wrist[i]
                state.qpos[kin.finger_qadr] = fingers[i]
                for _ in range(2):
                    moved = False
                    for name, flag in moving.items():
                        if flag:
                            continue
                        distance, direction = clearance_to_object(scratch, state, hands_all[side],
                                                                  object_geoms[name])
                        if not np.isfinite(distance) or distance >= static_clearance_m:
                            continue
                        offset = (static_clearance_m - distance) * direction
                        wrist[i, :3] += offset
                        push[i] += offset
                        state.qpos[kin.wrist_qadr:kin.wrist_qadr + 7] = wrist[i]
                        moved = True
                    if not moved:
                        break
            solutions[side] = (wrist, fingers, targets)
            diagnostics[f"{side}_static_push_cm"] = 100 * np.linalg.norm(push, axis=1)

    # (3) Grasp shaping on the manipulated object, with the object placed at its reference pose.
    surfaces = {name: object_surface_points(model, model.body(f"object_{name}").id) for name in demo.part_order}
    if grasp_penetration_m is not None or grasp_gap_m:
        scratch = mujoco.MjModel.from_xml_path(str(task.scene_xml))
        state = mujoco.MjData(scratch)
        object_geoms = {name: colliding_geoms(scratch, scratch.body(f"object_{name}").id)
                        for name in demo.part_order}
        fingers_geoms = {side: finger_geoms(scratch, side) for side in task.hand_sides}
        for side in task.hand_sides:
            kin = kinematics[side]
            wrist, fingers, targets = solutions[side]
            adjusted = targets.copy()
            clearance = np.full((count, 5), np.nan)
            for i in range(count):
                tip_points = targets[i, 1:][list(TIP_ROWS)]
                touching = np.zeros(5, dtype=bool)
                for name in demo.part_order:
                    position, quaternion = demo.part_pose(name)
                    surface = surfaces[name] @ quat_to_matrix(quaternion[i]).T + position[i]
                    if not moving[name]:
                        continue
                    for k in range(5):
                        if np.linalg.norm(surface - tip_points[k], axis=1).min() < contact_radius_m:
                            touching[k] = True
                if not touching.any():
                    continue
                state.qpos[:] = scratch.qpos0
                for name in demo.part_order:
                    position, quaternion = demo.part_pose(name)
                    set_object_pose(scratch, state, name,
                                    np.concatenate([position[i], quaternion[i] / np.linalg.norm(quaternion[i])]))
                state.qpos[kin.wrist_qadr:kin.wrist_qadr + 7] = wrist[i]
                state.qpos[kin.finger_qadr] = fingers[i]
                q = np.clip(fingers[i], kin.lo, kin.hi)
                for _ in range(grasp_iterations):
                    moved = False
                    for k, finger in enumerate(("thumb", "index", "middle", "ring", "pinky")):
                        if not touching[k]:
                            continue
                        distance, near_finger, near_object = min(
                            (finger_clearance(scratch, state, fingers_geoms[side][finger], object_geoms[name])
                             for name in demo.part_order if moving[name]), key=lambda item: item[0])
                        wanted = -grasp_penetration_m
                        clearance[i, k] = distance
                        shift = wanted - distance
                        if abs(shift) < 5e-5 or not np.isfinite(distance):
                            continue
                        direction = near_finger - near_object
                        norm = float(np.linalg.norm(direction))
                        if norm < 1e-9:
                            continue
                        offset = shift * direction / norm
                        for row in ((2, 6, 10, 14, 18)[k], list(TIP_ROWS)[k]):
                            adjusted[i, 1 + row] += offset
                        moved = True
                    if not moved:
                        break
                    q, _ = solve_frame(kin, wrist[i], adjusted[i, 1:], q, weights)
                    state.qpos[kin.finger_qadr] = q
            q = np.clip(np.zeros(len(kin.lo)), kin.lo, kin.hi)
            solved = []
            for i in range(count):
                q, _ = solve_frame(kin, wrist[i], adjusted[i, 1:], q, weights)
                solved.append(q.copy())
            solutions[side] = (wrist, np.array(solved), targets)
            diagnostics[f"{side}_finger_object_clearance_mm"] = 1000 * clearance

    for side in task.hand_sides:
        kin = kinematics[side]
        wrist, fingers, targets = solutions[side]
        error, tip_error = [], []
        for i in range(count):
            distance = np.linalg.norm(kin.keypoints(wrist[i], fingers[i]) - targets[i, 1:], axis=1)
            error.append(float(distance.mean()))
            tip_error.append(float(distance[list(TIP_ROWS)].mean()))
        plan[f"{side}_wrist"] = wrist
        plan[f"{side}_fingers"] = fingers
        diagnostics[f"{side}_keypoint_error_cm"] = 100 * np.array(error)
        diagnostics[f"{side}_tip_error_cm"] = 100 * np.array(tip_error)
    plan.update(diagnostics)
    for name, (position, quaternion) in references.items():
        plan[f"object_{name}_reference"] = np.concatenate(
            [position[:count], quaternion[:count]], axis=1)
    plan["moving_objects"] = [name for name, flag in moving.items() if flag]
    # The hand that holds the moving object: the one whose fingertips stay closest to it.
    if plan["moving_objects"]:
        closest = {}
        for side in task.hand_sides:
            targets = solutions[side][2]
            distance = np.inf
            for i in range(0, count, 5):
                for name in plan["moving_objects"]:
                    position, quaternion = references[name]
                    surface = surfaces[name] @ quat_to_matrix(quaternion[i]).T + position[i]
                    for tip in targets[i, 1:][list(TIP_ROWS)]:
                        distance = min(distance, float(np.linalg.norm(surface - tip, axis=1).min()))
            closest[side] = distance
        held = min(closest, key=closest.get)
    else:
        held = plan["sides"][0]
    plan["held_side"] = held
    return plan
