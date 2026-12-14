"""Offline plan: keypoint IK retarget of the reference hand, with optional in-hand twist gait.

plan(task) -> dict with per-reference-frame (30 Hz) arrays:
  q    [T, 22]  left finger joint targets (task joint order)
  pos  [T, 3]   left wrist world position target
  quat [T, 4]   left wrist world orientation target (wxyz)
"""
import numpy as np
from scipy.spatial.transform import Rotation as R

from handik import Hand, ik_frame, quat_wxyz, solve_first, MANO_TO_BENCH

TIP_IDX = [4, 8, 12, 16, 20]


def reference_keypoints(task, side="left"):
    """The benchmark's 21 human keypoints per frame (wrist, thumb..pinky base->tip)."""
    return np.asarray(task.demo.hands[side].joints_m)[:, MANO_TO_BENCH]


def retarget(task, side="left", n_starts=60, seed=0):
    ref = reference_keypoints(task, side)
    hand = Hand(task.scene_xml, side)
    wt = np.ones(21)
    wt[TIP_IDX] = 2.0
    q, pos, rot, _ = solve_first(hand, ref[0], n_starts=n_starts, seed=seed, kp_weight=wt)
    T = len(ref)
    Q, POS, QUAT = np.zeros((T, hand.nq)), np.zeros((T, 3)), np.zeros((T, 4))
    for t in range(T):
        q, pos, rot, _ = ik_frame(hand, ref[t], q, pos, quat_wxyz(rot), w_joint=3e-3, q_prior=q,
                                  kp_weight=wt, iters=25)
        Q[t], POS[t], QUAT[t] = q, pos, quat_wxyz(rot)
    return {"q": Q, "pos": POS, "quat": QUAT, "hand": hand, "ref": ref}


def build(task):
    """The plan streamed by main.py."""
    return retarget(task)
