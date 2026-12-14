"""Build the per-frame hand plan from the reference demonstration.

Output (``plan_left.npz``) holds, on the 30 Hz reference grid:

* ``time_s`` (T,)
* ``wrist_pos`` (T, 3), ``wrist_quat`` (T, 4) wxyz with a continuous sign: the world pose of the
  hand's wrist measurement frame, i.e. exactly the target of the ``vw_free_sharpa_wave`` pose joint.
* ``finger_q`` (T, 22) in ``finger_joint_names`` order.
* ``keypoint_local`` (T, 21, 3): reference keypoints in the wrist frame, kept for diagnostics.

Usage
-----
    python -m retarget.build_plan --task /path/to/task --side left --output plan_left.npz
"""

import argparse

import numpy as np


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", required=True, help="Task package directory")
    parser.add_argument("--side", default="left", choices=("left", "right"))
    parser.add_argument("--output", required=True, help="Plan .npz path")
    parser.add_argument("--iterations", type=int, default=40, help="IK iterations per finger")
    parser.add_argument("--smooth", type=int, default=5, help="Finger de-jitter window (frames)")
    parser.add_argument("--wrist-smoothing", type=float, default=0.0,
                        help="Extra low-pass on the wrist track (0 disables)")
    parser.add_argument("--grasp-close", type=float, default=0.0,
                        help="Metres to pull each distal/fingertip target towards the object axis")
    parser.add_argument("--grasp-part", help="Object part whose axis the grasp closes on")
    parser.add_argument("--grasp-clearance", type=float, default=None,
                        help="Keep each distal/fingertip keypoint this far (m) outside the object surface")
    parser.add_argument("--grasp-radius", type=float, default=0.0275, help="Object radius (m) of the part")
    parser.add_argument("--grasp-rounds", type=int, default=3, help="Steering rounds of the grasp refinement")
    parser.add_argument("--keep-outside", type=float, default=None,
                        help="Push distal/fingertip targets at least this far (m) outside the object surface")
    return parser.parse_args(argv)


def continuous_quat(quat):
    quat = np.array(quat, dtype=float, copy=True)
    for i in range(1, len(quat)):
        if np.dot(quat[i], quat[i - 1]) < 0:
            quat[i] *= -1.0
    return quat


def low_pass(signal, alpha):
    if alpha <= 0:
        return signal
    out = np.array(signal, dtype=float, copy=True)
    for i in range(1, len(out)):
        out[i] = (1 - alpha) * out[i] + alpha * out[i - 1]
    return out


def close_grasp(task, part, keypoints, wrist_pos, wrist_rot, amount):
    """Pull the distal keypoints of every finger towards the object's surface.

    The human cupped the object with the fingertips about a centimetre away from it, so a robot
    hand that copies those keypoints never presses on the object.  Moving each distal target
    towards the object's axis turns the copy into a grasp while keeping the keypoint error small.
    """
    from .kinematics import quat_to_matrix

    part_pos, part_quat = task.demo.part_pose(part)
    rot = quat_to_matrix(part_quat)
    axis_world = rot @ np.array([0.0, 1.0, 0.0])
    center_local = np.einsum("tji,tj->ti", wrist_rot, part_pos - wrist_pos)
    axis_local = np.einsum("tji,tj->ti", wrist_rot, axis_world)
    local = np.einsum("tji,tkj->tki", wrist_rot, keypoints - wrist_pos[:, None, :])
    out = np.array(local, dtype=float, copy=True)
    distal = ((2, 3), (6, 7), (10, 11), (14, 15), (18, 19))
    for distal_index, tip_index in distal:
        for index, scale in ((distal_index, 0.5 * amount), (tip_index, amount)):
            point = out[:, index, :]
            offset = point - center_local
            axial = np.sum(offset * axis_local, axis=-1, keepdims=True)
            radial = offset - axial * axis_local
            norm = np.linalg.norm(radial, axis=-1, keepdims=True)
            keep = np.clip(1.0 - scale / np.maximum(norm, 1e-6), 0.0, 1.0)
            out[:, index, :] = center_local + axial * axis_local + radial * keep
    return np.einsum("tij,tkj->tki", wrist_rot, out) + wrist_pos[:, None, :]


def keep_outside(task, part, keypoints, wrist_pos, wrist_rot, margin, radius, half_length=0.08):
    """Never aim a distal keypoint deeper than ``margin`` into the object.

    Copying the human keypoints drives the robot's fingertip pads a centimetre into the object at
    most frames, which pushes it out of the hand.  Where the reference is inside the surface (or
    closer than ``margin``), the radial part of the target is moved out to ``radius + margin``
    while the axial position is kept.
    """
    from .kinematics import quat_to_matrix

    part_pos, part_quat = task.demo.part_pose(part)
    axis_world = quat_to_matrix(part_quat) @ np.array([0.0, 1.0, 0.0])
    local = np.einsum("tji,tkj->tki", wrist_rot, keypoints - wrist_pos[:, None, :])
    out = np.array(local, dtype=float, copy=True)
    centre = np.einsum("tji,tj->ti", wrist_rot, part_pos - wrist_pos)
    axis = np.einsum("tji,tj->ti", wrist_rot, axis_world)
    for index in (2, 3, 6, 7, 10, 11, 14, 15, 18, 19):
        offset = out[:, index, :] - centre
        axial = np.sum(offset * axis, axis=-1, keepdims=True)
        radial = offset - axial * axis
        norm = np.linalg.norm(radial, axis=-1, keepdims=True)
        inside = (norm[..., 0] < radius + margin) & (np.abs(axial[..., 0]) < half_length)
        scale = np.where(inside, (radius + margin) / np.maximum(norm[..., 0], 1e-6), 1.0)
        out[:, index, :] = centre + axial * axis + radial * scale[..., None]
    return np.einsum("tij,tkj->tki", wrist_rot, out) + wrist_pos[:, None, :]


def surface_clearance(points, center, axis, radius):
    """Radial distance of points to the object's axis minus its radius, and the radial unit vectors.

    ``points``, ``center`` are (T, K, 3) and (T, 3); ``axis`` is (T, 3) unit.
    """
    offset = points - center[:, None, :]
    axial = np.sum(offset * axis[:, None, :], axis=-1, keepdims=True)
    radial = offset - axial * axis[:, None, :]
    norm = np.linalg.norm(radial, axis=-1, keepdims=True)
    direction = radial / np.maximum(norm, 1e-9)
    return norm[..., 0] - radius, direction, axial[..., 0]


def refine_grasp(task, part, targets, wrist_pos, wrist_rot, chain, model, side, *, q=None,
                 iterations=40, rounds=3, clearance=0.002, radius=0.0275):
    """Steer the finger IK targets so the distal keypoints hug the object surface.

    Copying the human keypoints puts the robot's fingertips up to two centimetres inside the
    object, which ejects it from the hand instead of holding it.  Each round measures where the
    solved fingers actually are, moves the distal targets by the difference between the measured
    clearance and the wanted one, and solves again.
    """
    from . import plan as plan_module

    part_pos, part_quat = task.demo.part_pose(part)
    from .kinematics import quat_to_matrix

    axis_world = quat_to_matrix(part_quat) @ np.array([0.0, 1.0, 0.0])
    distal = ((2, 3), (6, 7), (10, 11), (14, 15), (18, 19))
    frames = len(wrist_pos)
    current = np.array(targets, dtype=float, copy=True)
    solved = q
    for _ in range(rounds):
        reference = {"keypoints": current, "wrist_pos": wrist_pos, "wrist_rot": wrist_rot}
        solved, _ = plan_module.solve_hand(model, reference, side, iterations=iterations)
        position, _ = chain.forward(solved, np.zeros((frames, 3)), np.broadcast_to(np.eye(3), (frames, 3, 3)))
        achieved_local = np.stack([position[:, chain.body_index(n), :]
                                   for n in plan_module.keypoint_bodies(side)], axis=1)
        achieved = np.einsum("tij,tkj->tki", wrist_rot, achieved_local) + wrist_pos[:, None, :]
        gap, direction, _ = surface_clearance(achieved, part_pos, axis_world, radius)
        point_local = np.einsum("tji,tkj->tki", wrist_rot, current - wrist_pos[:, None, :])
        achieved_gap, achieved_direction, _ = surface_clearance(
            np.einsum("tij,tkj->tki", wrist_rot, achieved_local) + wrist_pos[:, None, :],
            part_pos, axis_world, radius)
        # Only the outward direction is corrected in the wrist frame of the current target.
        target_gap, target_direction, _ = surface_clearance(
            np.einsum("tij,tkj->tki", wrist_rot, point_local) + wrist_pos[:, None, :],
            part_pos, axis_world, radius)
        for distal_index, tip_index in distal:
            for index, weight in ((distal_index, 0.5), (tip_index, 1.0)):
                wanted = np.clip(target_gap[:, index], -clearance, clearance)
                delta = (wanted - achieved_gap[:, index]) * weight
                goal_world = achieved[:, index, :] + delta[:, None] * achieved_direction[:, index, :]
                goal_local = np.einsum("tji,tj->ti", wrist_rot, goal_world - wrist_pos)
                # Keep the correction bounded so a single round cannot fling the finger.
                step = np.linalg.norm(goal_local - point_local[:, index, :], axis=-1, keepdims=True)
                scale = np.minimum(1.0, 0.02 / np.maximum(step, 1e-9))
                point_local[:, index, :] += (goal_local - point_local[:, index, :]) * scale
        current = np.einsum("tij,tkj->tki", wrist_rot, point_local) + wrist_pos[:, None, :]
        del achieved_direction
    reference = {"keypoints": current, "wrist_pos": wrist_pos, "wrist_rot": wrist_rot}
    solved, tracking = plan_module.solve_hand(model, reference, side, iterations=iterations)
    position, _ = chain.forward(solved, np.zeros((frames, 3)), np.broadcast_to(np.eye(3), (frames, 3, 3)))
    achieved_local = np.stack([position[:, chain.body_index(n), :]
                               for n in plan_module.keypoint_bodies(side)], axis=1)
    achieved = np.einsum("tij,tkj->tki", wrist_rot, achieved_local) + wrist_pos[:, None, :]
    gap, _, _ = surface_clearance(achieved, part_pos, axis_world, radius)
    return solved, current, gap, tracking


def main(argv=None):
    args = parse_args(argv)
    import mujoco

    import h2r_io

    from . import plan as plan_module

    task = h2r_io.load_task(args.task)
    if args.side not in task.hand_sides:
        raise SystemExit(f"task does not use the {args.side} hand: {task.hand_sides}")
    keypoints, wrist_pos, mano_quat = plan_module.human_keypoints(task.demo, args.side)
    wrist_rot = plan_module.wrist_rotations(mano_quat, args.side)
    from .kinematics import matrix_to_quat

    wrist_quat = continuous_quat(matrix_to_quat(wrist_rot))
    targets = keypoints
    if args.grasp_close > 0.0:
        targets = close_grasp(task, args.grasp_part or task.demo.part_order[0], keypoints, wrist_pos,
                              wrist_rot, args.grasp_close)
    if args.keep_outside is not None:
        targets = keep_outside(task, args.grasp_part or task.demo.part_order[0], targets, wrist_pos,
                               wrist_rot, args.keep_outside, args.grasp_radius)
    reference = {"keypoints": targets, "wrist_pos": wrist_pos, "wrist_rot": wrist_rot}
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    chain = plan_module.make_chain(model, args.side)
    q, residual = plan_module.solve_hand(model, reference, args.side, iterations=args.iterations)
    if args.grasp_clearance is not None:
        part = args.grasp_part or task.demo.part_order[0]
        q, targets, clearance, tracking = refine_grasp(
            task, part, targets, wrist_pos, wrist_rot, chain, model, args.side,
            q=q, iterations=args.iterations, rounds=args.grasp_rounds,
            clearance=args.grasp_clearance, radius=args.grasp_radius)
        residual = tracking
    if args.smooth and args.smooth > 1:
        q = plan_module.smooth_joint_track(q, window=args.smooth)
    wrist_pos_out = low_pass(wrist_pos, args.wrist_smoothing)
    from .kinematics import quat_to_matrix

    position, _ = chain.forward(q, np.zeros((len(q), 3)), np.broadcast_to(np.eye(3), (len(q), 3, 3)))
    achieved = np.stack([position[:, chain.body_index(n), :] for n in plan_module.keypoint_bodies(args.side)], axis=1)
    target_local = np.einsum("tji,tkj->tki", wrist_rot, targets - wrist_pos[:, None, :])
    tracking = np.linalg.norm(achieved - target_local[:, 1:], axis=-1)
    contact = np.linalg.norm(achieved - np.einsum("tji,tkj->tki", wrist_rot,
                                                  keypoints - wrist_pos[:, None, :])[:, 1:], axis=-1)
    keypoint_local = np.einsum("tji,tkj->tki", wrist_rot, keypoints - wrist_pos[:, None, :])
    np.savez_compressed(
        args.output,
        time_s=np.asarray(task.demo.time_s, dtype=float),
        wrist_pos=wrist_pos_out,
        wrist_quat=wrist_quat,
        finger_q=q,
        finger_joint_names=np.array(chain.joint_names),
        keypoint_local=keypoint_local,
        contact_residual_m=contact,
        grip_target_local=target_local,
        reference_keypoints=keypoints,
        stride_ticks=np.array(1),
    )
    fingertips = residual[:, (3, 7, 11, 15, 19)]
    achieved_fingertips = contact[:, (3, 7, 11, 15, 19)]
    print(f"wrote {args.output}: {q.shape[0]} frames, {q.shape[1]} finger joints")
    print(f"IK residual to IK target: keypoints {100 * tracking.mean():.2f} cm, "
          f"worst frame {100 * tracking.mean(axis=1).max():.2f} cm")
    print(f"achieved vs human reference: keypoints {100 * contact.mean():.2f} cm, "
          f"fingertips {100 * achieved_fingertips.mean():.2f} cm, "
          f"worst frame {100 * contact.mean(axis=1).max():.2f} cm")


if __name__ == "__main__":
    main()
