"""DexRetargetBench controller entry point (hot3d/P0001_9b6feab7_seg017, vw_free_sharpa_wave).

Two sub-commands:
  python main.py build --task TASK --spec SPEC --out plan.npz [shaping options]
      Rebuild the joint-target plan from the task (keypoint IK + grasp shaping + servo feedforward).
  python main.py --socket SOCK [--plan plan.npz] [--method NAME]
      Serve the plan to a running `h2r-bench evaluate-server` (default plan: plan.npz next to this file).
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        from method.build_plan import main as build_main
        build_main(sys.argv[2:])
        return
    from method.controller import run
    p = argparse.ArgumentParser(description="Serve the precomputed plan to the evaluation server")
    p.add_argument("--socket", required=True)
    p.add_argument("--plan", default=str(HERE / "plan.npz"))
    p.add_argument("--method", default="opus-ik-squeeze")
    p.add_argument("--hz", type=float, default=60.0, help="control rate")
    p.add_argument("--task", default=None, help="task directory (needed by the closed-loop hand feedback)")
    p.add_argument("--lead", type=float, default=None, help="target time lead (s); default from plan")
    a = p.parse_args()
    run(a.socket, a.plan, a.method, a.hz, a.lead, a.task)


if __name__ == "__main__":
    main()
