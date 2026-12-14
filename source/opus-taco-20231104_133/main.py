"""DexRetargetBench method: reference-driven IK retargeting of a MANO hand demo onto the vw_free SHARPA hand.

Two entry points:
  plan     build the control-rate plan (wrist poses + IK finger angles) from a sealed task package;
  control  connect to `h2r-bench evaluate-server` and play the plan back as joint targets.

    python main.py plan    --task /path/to/task --output assets/plan.npz
    python main.py control --socket /tmp/h2r.sock --plan assets/plan.npz --method mano-ik-playback
"""

import argparse
import json
import sys

import numpy as np


# Settings of the submitted plan: object-aware pre-grasp fingertip targets on the ruler ("tool"), fingertips
# weighted 3x in the finger IK, wrist pose from the human MANO wrist with inverse-dynamics servo feedforward.
FINAL_CONFIG = dict(grasp_part="tool", grasp_mode="pregrasp", squeeze_m=0.006, contact_m=0.012, tip_weight=3.0,
                    open_m=0.012, approach_frames=8, close_frames=6, z_margin_m=0.004, hand_sync=False,
                    merge_gap=4, full_ik=False, feedforward=True)


def build(args):
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from plan import build_plan
    plan = build_plan(args.task, control_hz=args.control_hz, ik_iters=args.ik_iters,
                      smooth_window_s=args.smooth_window_s, **FINAL_CONFIG)
    np.savez_compressed(args.output, **plan)
    sides = [str(s) for s in plan["hand_sides"]]
    print(json.dumps({"output": args.output, "n_ctrl": int(plan["n_ctrl"]), "n_ref": int(plan["n_ref"]),
                      "control_hz": float(plan["control_hz"]),
                      "ik_cost_m": {s: float(plan[f"ik_cost_m_{s}"]) for s in sides}}, indent=1))


def control(args):
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from control import run_client
    data = np.load(args.plan, allow_pickle=True)
    plan = {key: data[key] for key in data.files}
    params = dict(lead_s=args.lead_s, alpha_p=args.alpha_p, alpha_r=args.alpha_r, k_finger=args.k_finger)
    run_client(args.socket, plan, args.method, params=params,
               controller_record={"name": "mano-ik-plan-playback", "plan_sha256": args.plan_sha256,
                                  "plan": args.plan, "parameters": params},
               verbose=args.verbose)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("plan", help="build the control-rate plan from a task package")
    p.add_argument("--task", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--control-hz", type=float, default=300.0)
    p.add_argument("--ik-iters", type=int, default=30)
    p.add_argument("--smooth-window-s", type=float, default=0.06)
    p.set_defaults(func=build)

    c = sub.add_parser("control", help="play the plan back to an evaluation server")
    c.add_argument("--socket", required=True)
    c.add_argument("--plan", required=True)
    c.add_argument("--method", required=True)
    c.add_argument("--plan-sha256", default=None)
    c.add_argument("--lead-s", type=float, default=0.0)
    c.add_argument("--alpha-p", type=float, default=0.0)
    c.add_argument("--alpha-r", type=float, default=0.0)
    c.add_argument("--k-finger", type=float, default=0.0)
    c.add_argument("--verbose", action="store_true")
    c.set_defaults(func=control)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
