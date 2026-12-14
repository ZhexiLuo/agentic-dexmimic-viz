"""Build the robot plan: IK retargeting (cached) + grip shaping of finger targets."""

import os
import pickle
import numpy as np
import mujoco

from retarget import retarget_hand, retarget_hand_collision, stick_axes, contact_schedule

FLEX_SUFFIXES = ("MCP_FE", "PIP", "DIP", "thumb_IP", "thumb_MCP_FE")


def ik_plan(task, cache_path=None, verbose=False, w_anchor=6.0):
    """Two-stage retargeting per hand, cached as a pickle next to main.py.

    1. keypoint IK (retarget_hand): wrist pose + 22 finger joints to the 21 MANO keypoints;
    2. contact-aware IK (retarget_hand_collision) warm-started from 1: same keypoint objective, plus
       no penetration of any hand collision hull into either stick, scheduled fingertips touching the stick,
       and (w_anchor > 0) the touching pad pinned to a point fixed in the stick frame.
    """
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    axes = stick_axes(task.demo)
    plans = {}
    for s in task.hand_sides:
        base = retarget_hand(model, task.robot.semantics, task.demo, s, verbose=verbose)
        sched = contact_schedule(task.demo, s, axes)
        kw = {"w_anchor": w_anchor} if w_anchor else {}
        plans[s] = retarget_hand_collision(model, task.robot.semantics, task.demo, s, sched, base,
                                           verbose=verbose, **kw)
    if cache_path:
        with open(cache_path, "wb") as f:
            pickle.dump(plans, f)
    return plans


def build_plan(task, ik, squeeze=0.1, squeeze_fingers=None, contact_only=False, ramp_frames=6):
    """Finger targets = IK joints + `squeeze` rad extra flexion (pressing into the held stick).

    With contact_only, the squeeze is applied only to fingers scheduled to touch a stick, ramped in and out.
    """
    sem = task.robot.semantics
    fingers = ("thumb", "index", "middle", "ring", "pinky")
    hands = {}
    for side in task.hand_sides:
        p = ik[side]
        q = np.array(p["q"], dtype=float).copy()
        T = len(q)
        if contact_only and "sched" in p:
            on = (np.asarray(p["sched"]) >= 0).astype(float)
            kernel = np.ones(2 * ramp_frames + 1) / (2 * ramp_frames + 1)
            gain = np.stack([np.convolve(np.pad(on[:, f], ramp_frames, mode="edge"), kernel, "valid")
                             for f in range(5)], 1)
        else:
            gain = np.ones((T, 5))
        for k, name in enumerate(p["joints"]):
            base = name[len(side) + 1:]
            finger = base.split("_")[0]
            if squeeze_fingers is not None and finger not in squeeze_fingers:
                continue
            if any(base.endswith(s) for s in FLEX_SUFFIXES):
                q[:, k] += squeeze * gain[:, fingers.index(finger)]
        hands[side] = dict(pos=p["pos"], quat=p["quat"], q=q, joints=p["joints"],
                           wrist_joint=sem["hands"][side]["arm"]["joints"][0])
    return {"hands": hands, "servos": sem["pose_servos"]}


def idle_targets(task):
    """Unused hand (if any) stays at rest; not needed for bimanual tasks."""
    return {}
