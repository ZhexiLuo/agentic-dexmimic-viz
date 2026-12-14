"""Fixed correspondence between the human MANO hand and the Sharpa Wave robot hand.

Copied from the benchmark's per-hand configuration (`conf/evaluation/hands/sharpa_wave/`):
`keypoints.yaml` (robot bodies used as the 21 hand keypoints), `correspondence.yaml`
(MANO wrist axes in the wrist measurement frame and the fingertip vertices) and the MANO
keypoint order used by the scoring specification (`specification.py: MANO_KEYPOINT_INDICES`).

A method may use its own correspondence internally; this module mirrors the benchmark's so that
the controller optimises exactly the quantity that is scored.
"""

# The wrist measurement frame is keypoint 0; these bodies are keypoints 1..20, from the base to
# the tip of each finger, in thumb/index/middle/ring/pinky order (keypoints.yaml).
KEYPOINT_BODIES = (
    "thumb_MC", "thumb_PP", "thumb_DP", "thumb_fingertip",
    "index_PP", "index_MP", "index_DP", "index_fingertip",
    "middle_PP", "middle_MP", "middle_DP", "middle_fingertip",
    "ring_PP", "ring_MP", "ring_DP", "ring_fingertip",
    "pinky_PP", "pinky_MP", "pinky_DP", "pinky_fingertip",
)

# Index of the five fingertips inside the 21-keypoint ordering (1 + four per finger).
FINGERTIP_INDICES = (4, 8, 12, 16, 20)

# MANO joint order of each keypoint: wrist, then thumb/index/middle/ring/pinky chains, tips last
# (specification.py: MANO_KEYPOINT_INDICES; reference.npz stores `MANO 16 + tips`).
MANO_KEYPOINT_INDICES = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)

# MANO axes expressed in the wrist measurement frame, per hand (correspondence.yaml). The columns
# are the MANO x, y, z axes: R_mano = R_wrist @ MANO_AXES[side].
MANO_AXES_IN_WRIST_FRAME = {
    "left": ((0.0, -1.0, 0.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0)),
    "right": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (-1.0, 0.0, 0.0)),
}

# Hand keypoints weighted slightly above the rest so the stricter fingertip limit is met with margin.
def keypoint_weights(fingertip_weight=1.4):
    weights = [1.0] * 20
    for index in (3, 7, 11, 15, 19):  # fingertip body of each finger inside KEYPOINT_BODIES
        weights[index] = fingertip_weight
    return weights
