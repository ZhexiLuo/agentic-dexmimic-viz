"""Offline planner: keypoint IK for both hands + grasp shaping and collision clearance for the carried card.

Produces plan.npz: per-frame (30 Hz) wrist pose (position + rotation vector) and 22 finger joints per hand, plus the
card reference used by the (optional, disabled by default) object feedback.
"""
import json

import numpy as np
import mujoco

from retarget import human_keypoints, retarget_hand, retarget_hand_fast, errors
from grasp import shape_targets, squeeze_schedule
from clearance import separation_offsets, hand_separation_offsets

CARRIED = "o02_0055_00001"   # the card picked up by the right hand
OTHER = "o02_0054_00001"     # the slab the card is pressed against

# Final configuration (plan "Q2" in the development log; officially evaluated 5/5).
CONFIG = {
    # pinch squeeze in the card frame: thumb distal keypoints -1 cm along x, index/middle +1 cm along x
    "offsets": {"thumb": [-0.01, 0, 0.0], "index": [0.01, 0, 0], "middle": [0.01, 0, 0]},
    # pinch keypoints at least 2 mm above the card mid-plane (avoid wedging under the card)
    "y_band": [0.002, 1.0],
    "ramp": [0, 1],                 # squeeze active from the first frame
    "release": [782, 795],          # release while the card is set back on the table
    "anchor": False,
    "clearance_left": -1, "clearance_right": -1,   # table barrier disabled (the -1 m offset is never active)
    "sep_allow": 0.002,             # card vs slab: at most 2 mm hull penetration
    "left_sep_allow": 0.003,        # left hand vs slab: at most 3 mm hull penetration
}


def build(task, cfg=None, log=print):
    cfg = dict(CONFIG if cfg is None else cfg)
    d = task.demo
    m = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    table = d.environment["table"]
    top = table["pos_m"][2] + table["size_m"][2] / 2
    X = {}
    for side in task.hand_sides:
        tg = human_keypoints(d.hands[side].joints_m)
        # stage 1: bounded trust-region least squares (scipy), warm-started frame to frame
        base = retarget_hand(m, side, tg)
        # stage 2: analytic-Jacobian Gauss-Newton refinement from the stage-1 solution
        X[side] = retarget_hand_fast(m, side, tg, init=base, zmin=top + cfg.get(f"clearance_{side}", 0.004))
        kp, tip = errors(m, side, X[side], tg)
        log(f"{side} IK vs human: keypoint max {kp.max():.3f} m, fingertip max {tip.max():.3f} m")
    if cfg.get("left_sep_allow") is not None:
        offl = hand_separation_offsets(task, "left", X["left"], OTHER, allow=cfg["left_sep_allow"])
        tgl = human_keypoints(d.hands["left"].joints_m) + offl[:, None, :]
        X["left"] = retarget_hand_fast(m, "left", tgl, init=X["left"], zmin=top + cfg.get("clearance_left", 0.004))
        log(f"left hand slab clearance: max shift {np.linalg.norm(offl, axis=1).max():.3f} m")
    pos, q = d.part_pose(CARRIED)
    tg = human_keypoints(d.hands["right"].joints_m)
    if cfg.get("sep_allow") is not None:
        off = separation_offsets(task, CARRIED, OTHER, allow=cfg["sep_allow"])
        pos = pos + off
        tg = tg + off[:, None, :]
        log(f"card slab clearance: max shift {np.linalg.norm(off, axis=1).max():.3f} m")
    sched = squeeze_schedule(len(tg), tuple(cfg.get("ramp", (0, 40))), tuple(cfg.get("release", (782, 795))))
    tg2 = shape_targets(tg, pos, q, cfg["offsets"], cfg.get("y_band"), sched, cfg.get("anchor", False))
    X["right"] = retarget_hand_fast(m, "right", tg2, init=X["right"], zmin=top + cfg.get("clearance_right", 0.004))
    for side in task.hand_sides:
        kp, tip = errors(m, side, X[side], human_keypoints(d.hands[side].joints_m))
        log(f"final {side} plan vs human: keypoint max {kp.max():.3f} m, fingertip max {tip.max():.3f} m")
    fb = squeeze_schedule(len(tg), (45, 75), (770, 785))
    return dict(time_s=d.time_s, left=X["left"], right=X["right"], obj_name=CARRIED, obj_side="right",
                obj_pos=pos, obj_quat=q, fb_weight=fb, config=json.dumps(cfg))
