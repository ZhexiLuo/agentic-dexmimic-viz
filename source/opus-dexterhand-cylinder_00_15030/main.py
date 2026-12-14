#!/usr/bin/env python
"""Entry point of the hand-tracking retargeting controller for h2r-bench.

    python main.py --socket /tmp/h2r_eval.sock --method hand-plan-ik

The controller connects to the bench's evaluation server, proposes the initial robot pose of
``retarget/data/plan_left.npz`` at frame 0, and then plays the plan at 100 Hz with proportional
feedback on the measured wrist pose and finger angles.  Everything it needs (plan, kinematics,
interpolation) is inside this directory; it reads no benchmark files at run time.
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--socket", required=True, help="Unix socket printed by evaluate-server")
    parser.add_argument("--method", default="hand-plan-ik", help="Method identity declared for the run")
    parser.add_argument("--plan", default=os.path.join(HERE, "retarget", "data", "plan_left.npz"),
                        help="Per-frame plan built by retarget/build_plan.py")
    parser.add_argument("--no-feedback", action="store_true", help="Disable closed-loop correction")
    args = parser.parse_args(argv)
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    from retarget.controller import run

    run(args.socket, args.method, args.plan, feedback=not args.no_feedback)


if __name__ == "__main__":
    main()
