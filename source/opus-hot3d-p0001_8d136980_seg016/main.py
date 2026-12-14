"""Entry point: contact-aware keypoint IK plan + feedforward/feedback wrist servo controller for h2r-bench.

    python main.py --socket /tmp/h2r_x.sock --task /path/to/task [--method NAME] [--config config.json]

The IK plan is computed from the task at start-up (a few seconds) before connecting to the evaluation server.
Dependencies: numpy, scipy, mujoco, and h2r-io (the benchmark's task loader, from the bench checkout or
`pip install "h2r-io @ git+https://github.com/DexRetargetBench/h2r-bench.git@h2r-io-v0.2.0#subdirectory=packages/h2r-io"`).
When PYTHONPATH does not provide h2r_io, set H2R_IO_PATH to its `src` directory.
"""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

if os.environ.get("H2R_IO_PATH"):
    sys.path.insert(0, os.environ["H2R_IO_PATH"])

import controller  # noqa: E402

if __name__ == "__main__":
    if "--config" not in sys.argv:
        sys.argv += ["--config", str(HERE / "config.json")]
    if "--method" not in sys.argv:
        sys.argv += ["--method", "contact-ik-servo-ff"]
    controller.main()
