from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R

import phases
from reference_data import a, h, ids, m, r, rot, x


def outward_gap_cm(q: np.ndarray, frame: int) -> float:
    a.qpos[:] = q
    mj.mj_kinematics(m, a)
    base = R.from_quat(q[3:7], scalar_first=True)
    axes = base * r[0].inv() * rot[0]
    actual = axes.inv().apply(a.xpos[ids[1, 8::4]] - q[:3])
    target = rot[frame].inv().apply(h[frame, 1, 8::4] - x[frame])
    return 100 * (target[:, 0] - actual[:, 0]).mean()


def main() -> None:
    results = Path(__file__).resolve().parents[1] / "results"
    with np.load(results / "spec/surface_points.npz") as points:
        phases.grid = points["points"]
    window = slice(782, 817)
    print("seed first_frame total_over window_over peak_right_cm outward_gap_794_cm")
    for file in sorted((results / "rollout").glob("seed-*/physical.npz")):
        with np.load(file) as run:
            q = np.c_[run["object_bottom_pose"], run["object_q"], run["robot_q"]]
        ratios = phases.errors(q, 0, len(q))
        over = np.flatnonzero(ratios.max(axis=1) > 1)
        first = over[0] if over.size else "-"
        count = np.count_nonzero((over >= window.start) & (over < window.stop))
        peak = 3 * ratios[window, 7].max()
        gap = outward_gap_cm(q[794], 794)
        print(file.parent.name, first, over.size, count, f"{peak:.2f}", f"{gap:.2f}")


if __name__ == "__main__":
    main()
