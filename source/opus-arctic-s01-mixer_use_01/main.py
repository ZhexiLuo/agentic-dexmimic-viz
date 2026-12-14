"""Entry point: connect to an h2r-bench evaluate-server and run the keypoint-IK replay controller.

    python main.py --task <task dir> --socket /tmp/h2r_x.sock [--plan plan.npz] [--method <name>]

If --plan does not exist it is built from the task (keypoint IK + contact gates, see build_plan.py).
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import h2r_io  # noqa: E402
from controller import run  # noqa: E402

DEFAULTS = dict(ff_vel=1.0, ff_acc=1.0, carriage_mass=2.7, lead_s=0.0, control_ticks=5, squeeze_m=0.0,
                ff_racc=0.0, rot_inertia=0.2, fb_kp=0.0, fb_ki=0.0, fb_imax=0.02, fb_kr=0.0, fb_max_m=0.04, fb_max_rad=0.4, fb_fade_m=0.05)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--plan", default=str(HERE / "plan.npz"))
    ap.add_argument("--method", default="keypoint-ik-ff-squeeze")
    ap.add_argument("--params", default=str(HERE / "params.json"), help="JSON overrides of DEFAULTS")
    args = ap.parse_args()
    plan = Path(args.plan)
    if not plan.exists():
        cmd = [sys.executable, str(HERE / "build_plan.py"), "--task", args.task, "--output", str(plan)]
        subprocess.run(cmd, check=True)
    task = h2r_io.load_task(args.task)
    params = dict(DEFAULTS)
    if Path(args.params).exists():
        params.update(json.loads(Path(args.params).read_text()))
    params["pose_servos"] = task.robot.semantics["pose_servos"]
    params["plan_sha256"] = hashlib.sha256(plan.read_bytes()).hexdigest()
    run(args.socket, str(plan), args.method, params)


if __name__ == "__main__":
    main()
