"""h2r-bench controller entry point: collision-aware contact IK retargeting + feedforward plan playback.

    python main.py --task <TASK_DIR> --socket /tmp/h2r_x.sock --method <name>
"""

import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import h2r_io  # noqa: E402
from plan import ik_plan, build_plan  # noqa: E402
from controller import run  # noqa: E402

DEFAULTS = dict(squeeze=0.03, contact_only=True, lead_s=0.0, ff_gain=1.0, w_anchor=6.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--method", default="contact-ik-pinch")
    ap.add_argument("--cache", default=os.path.join(HERE, "ik_cache.pkl"))
    ap.add_argument("--config", default=os.path.join(HERE, "config.json"))
    ap.add_argument("--set", nargs="*", default=[], help="key=value overrides")
    args = ap.parse_args()
    cfg = dict(DEFAULTS)
    if os.path.exists(args.config):
        cfg.update(json.load(open(args.config)))
    for kv in args.set:
        k, v = kv.split("=", 1)
        cfg[k] = json.loads(v)
    task = h2r_io.load_task(args.task)
    ik = ik_plan(task, cache_path=args.cache, w_anchor=cfg["w_anchor"])
    plan = build_plan(task, ik, squeeze=cfg["squeeze"], squeeze_fingers=cfg.get("squeeze_fingers"),
                      contact_only=cfg["contact_only"])
    src = b"".join(open(os.path.join(HERE, f), "rb").read()
                   for f in ("retarget.py", "plan.py", "controller.py", "main.py"))
    if os.path.exists(args.cache):
        src += open(args.cache, "rb").read()
    info = {"name": "contact-ik-pinch", "config": cfg,
            "source_sha256": hashlib.sha256(src + json.dumps(cfg, sort_keys=True).encode()).hexdigest()}
    run(args.socket, plan, task.demo.time_s, args.method, info, lead_s=cfg["lead_s"], ff_gain=cfg["ff_gain"])


if __name__ == "__main__":
    main()
