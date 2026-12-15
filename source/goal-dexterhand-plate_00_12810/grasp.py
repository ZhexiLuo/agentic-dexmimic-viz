from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares


def vertices(model: mj.MjModel, data: mj.MjData, geom: int) -> np.ndarray:
    mesh = model.geom_dataid[geom]
    offset = model.mesh_vertadr[mesh]
    points = model.mesh_vert[offset : offset + model.mesh_vertnum[mesh]]
    return points @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]


angle = 0.67
normal = np.array([np.cos(angle), 0.0, -np.sin(angle)])
forward = np.array([np.sin(angle), 0.0, np.cos(angle)])


def grasp(scene: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model = mj.MjModel.from_xml_path(str(scene))
    data = mj.MjData(model)
    data.qpos[7:10] = 0
    data.qpos[36:39] = 1
    # Left pad geoms in thumb-to-pinky order in the supplied scene.
    pads = [15, 25, 35, 45, 57]
    links = [i for i in range(4, 58) if model.geom_group[i] == 3]
    signs = np.array([1 if 8 <= i <= 15 else -1 for i in links])
    indices = [links.index(i) for i in pads]
    seed = np.array([1.6, 0.06, 0.55, 0, 0.75] + [0.25, 0, 0.85, 0.55] * 3 + [0, 0.25, 0, 0.85, 0.55])
    aim = np.array([[-4, 122], [-28, 145], [-10, 129], [10, 125], [29, 136]])

    def loss(x: np.ndarray) -> np.ndarray:
        data.qpos[14:36] = x[:22]
        mj.mj_fwdPosition(model, data)
        # Signed clearances from the two plate faces, in millimeters.
        gaps = np.array(
            [
                (s * (vertices(model, data, i) @ normal * 1000 - x[22])).min() - 5
                for i, s in zip(links, signs)
            ]
        )
        residual = data.geom_xpos[pads, 1:] * 1000 - aim
        return np.r_[
            (gaps[indices] + 0.15) * 6,
            np.minimum(gaps + 0.35, 0) * 4,
            residual.ravel() * 0.7,
            (x[:22] - seed) * 3,
            (x[22] + 32) * 0.45,
        ]

    lo, hi = model.actuator_ctrlrange[:22].T
    x = least_squares(loss, np.r_[seed, -32], bounds=(np.r_[lo, -45], np.r_[hi, -15]), max_nfev=80).x
    data.qpos[14:36] = x[:22]
    mj.mj_fwdPosition(model, data)
    # Map the intended opposing pad forces to position-servo offsets.
    torque = np.zeros(model.nv)
    for i, force in zip(pads, [-6, 1.5, 1.5, 1.5, 1.5]):
        mj.mj_applyFT(
            model, data, force * normal, np.zeros(3), data.geom_xpos[i], model.geom_bodyid[i], torque
        )
    hold = np.clip(x[:22] + torque[12:34] / model.actuator_gainprm[:22, 0], lo, hi)
    bodies = [3, 5, 7, 8, 10, 12, 13, 14, 16, 18, 19, 20, 22, 24, 25, 26, 28, 31, 32, 33, 35]
    center = (normal * x[22] + forward * 119) * 0.001
    return data.xpos[bodies], center, x[:22], hold
