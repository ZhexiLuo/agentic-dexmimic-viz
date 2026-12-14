"""h2r-bench controller: keypoint-IK retargeting plan with object-anchored wrist correction.

    python main.py --socket /tmp/h2r.sock --method my-method [--plan data/plan.npz]
"""
import argparse
import hashlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from controller import run  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--socket", required=True)
    parser.add_argument("--method", default="sharpa-keypoint-ik")
    parser.add_argument("--plan", default=os.path.join(HERE, "data", "plan.npz"))
    parser.add_argument("--hold-gain", type=float, default=0.55, help="object drift correction gain")
    parser.add_argument("--max-correction-m", type=float, default=0.05)
    parser.add_argument("--alpha-t", type=float, default=0.207, help="position servo lag (kd/kp, s)")
    parser.add_argument("--beta-t", type=float, default=0.0067, help="position servo inertia term (m/kp, s^2)")
    parser.add_argument("--alpha-r", type=float, default=0.20, help="rotation servo lag (s)")
    parser.add_argument("--feedback", type=float, default=0.35, help="proportional wrist correction gain")
    parser.add_argument("--ramp-s", type=float, default=0.25, help="lead ramp-in time")
    parser.add_argument("--joint-lead", type=float, default=0.0, help="finger joint lead (s)")
    parser.add_argument("--grip-close",
                        default="right_thumb_MCP_FE,right_index_MCP_FE,right_middle_MCP_FE",
                        help="comma separated joints closed inside the grasp window")
    parser.add_argument("--grip-close-rad", type=float, default=0.4)
    parser.add_argument("--grip-start", type=float, default=0.8)
    parser.add_argument("--grip-stop", type=float, default=3.4)
    parser.add_argument("--grip-ramp", type=float, default=0.3)
    parser.add_argument("--grip-hold-limit", type=float, default=0.05)
    parser.add_argument("--wrist-twist-deg", type=float, default=0.0)
    parser.add_argument("--twist-start", type=float, default=0.0)
    parser.add_argument("--twist-stop", type=float, default=0.0)
    parser.add_argument("--twist-ramp", type=float, default=0.25)
    parser.add_argument("--press-m", type=float, default=0.0)
    parser.add_argument("--press-object", default="")
    parser.add_argument("--press-start", type=float, default=0.0)
    parser.add_argument("--press-stop", type=float, default=0.0)
    parser.add_argument("--press-ramp", type=float, default=0.25)
    parser.add_argument("--hold", action="append",
                        default=["right:object_o02_0049_00001:0.9:3.7"],
                        help="side:object:start_s:stop_s, an object the hand carries")
    args = parser.parse_args()
    holds = []
    for value in args.hold:
        side, name, start, stop = value.split(":")
        holds.append((side, name, float(start), float(stop)))
    with open(args.plan, "rb") as stream:
        sha256 = hashlib.sha256(stream.read()).hexdigest()
    options = {"alpha_t": args.alpha_t, "beta_t": args.beta_t, "alpha_r": args.alpha_r,
               "feedback": args.feedback, "hold_gain": args.hold_gain,
               "max_hold_correction": args.max_correction_m, "ramp_s": args.ramp_s,
               "joint_lead": args.joint_lead,
               "grip_close": [v for v in args.grip_close.split(",") if v], "grip_close_rad": args.grip_close_rad,
               "grip_start": args.grip_start, "grip_stop": args.grip_stop, "grip_ramp": args.grip_ramp,
               "grip_hold_limit": args.grip_hold_limit, "wrist_twist_deg": args.wrist_twist_deg,
               "twist_start": args.twist_start, "twist_stop": args.twist_stop, "twist_ramp": args.twist_ramp,
               "press_m": args.press_m, "press_object": args.press_object, "press_start": args.press_start,
               "press_stop": args.press_stop, "press_ramp": args.press_ramp}
    record = {"name": "keypoint-ik-plan", "plan": os.path.basename(args.plan), "plan_sha256": sha256,
              **options}
    reasons = run(args.socket, args.method, args.plan, record, holds=holds, **options)
    for seed in sorted(reasons):
        print(f"seed {seed}: {reasons[seed][0]} at tick {reasons[seed][1]}")


if __name__ == "__main__":
    main()
