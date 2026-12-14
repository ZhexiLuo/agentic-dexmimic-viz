"""Build the retargeting plan (plan.npz) from the task's human reference.

    python build_plan.py --task <task dir> [--params plan_params.json] [--output plan.npz]

Runs the contact-aware IK of retarget.py over every 30 Hz reference frame (about 30 s on one CPU core).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import h2r_io  # noqa: E402
from retarget import FINGERTIP_INDICES, retarget  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", required=True)
    parser.add_argument("--params", default=str(HERE / "plan_params.json"))
    parser.add_argument("--output", default=str(HERE / "plan.npz"))
    args = parser.parse_args()
    params = json.loads(Path(args.params).read_text()) if Path(args.params).is_file() else {}
    task = h2r_io.load_task(args.task)
    t0 = time.time()
    plan = retarget(task, **params)
    e = plan["keypoint_error_m"]
    print(f"plan built in {time.time() - t0:.1f} s: mean keypoint error {100 * e.mean():.2f} cm, "
          f"worst-frame fingertip error {100 * e[:, list(FINGERTIP_INDICES)].mean(1).max():.2f} cm")
    np.savez(args.output, **plan)


if __name__ == "__main__":
    main()
