"""DexRetargetBench controller for oakink2 scene_02 A001 (vw_free_sharpa_wave, both hands).

Subcommands
  plan      --task TASK [--out plan.npz]                 build the offline plan (keypoint IK + grasp shaping)
  control   --socket SOCK [--plan plan.npz]              run the controller client against an evaluate-server
  evaluate  --task TASK --root DIR [--plan plan.npz]     official sim-dr evaluation (mujoco, seeds 100-104, 5 workers)

All paths are relative to this file unless given. The benchmark packages (h2r_bench, h2r_io) must be importable
(PYTHONPATH) and the `h2r-bench` CLI must sit next to the Python interpreter (or be passed with --bench-bin).
"""
import argparse
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

METHOD = "kpik-pinch-playback"
# Controller settings used for the reported evaluation.
KI = 2.0          # integral gain (1/s) on the wrist position error
LEAD_S = 0.2      # wrist feed-forward time lead (pose-servo kd/kp)
FB_GAIN = 0.0     # object feedback disabled (see readme)


def cmd_plan(args):
    import numpy as np
    import h2r_io
    from planner import build

    t0 = time.time()
    task = h2r_io.load_task(args.task)
    plan = build(task)
    np.savez(args.out, **plan)
    print(f"plan written to {args.out} in {time.time() - t0:.1f} s")


def cmd_control(args):
    from controller import run
    run(args.socket, args.plan, METHOD, KI, LEAD_S, FB_GAIN)


def cmd_evaluate(args):
    bench = args.bench_bin or str(Path(sys.executable).with_name("h2r-bench"))
    plan = Path(args.plan)
    if not plan.is_file():
        cmd_plan(argparse.Namespace(task=args.task, out=str(plan)))
    root = Path(args.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)

    def run(*cmd):
        return subprocess.run(cmd, check=True, env=env, capture_output=True, text=True).stdout.strip()

    batch = run(bench, "create-evaluation-batch", "--root", str(root), "--label", args.label).splitlines()[-1]
    run(bench, "prepare-metrics", f"task={args.task}", f"batch={batch}", "name=case")
    seeds = [str(s) for s in args.seeds]
    run(bench, "declare-evaluation", "--batch", batch, "--method", METHOD, "--case", "case", "--task", args.task,
        "--spec", "inputs/metric-specs/case", "--run-prefix", "run", "--backend", "mujoco", "--modes", "sim-dr",
        "--seeds", *seeds, "--training-seed", "0")
    sock = f"/tmp/h2r_{secrets.token_hex(4)}.sock"
    log = open(Path(batch) / "logs" / "server.log", "w")
    server = subprocess.Popen([bench, "evaluate-server", f"task={args.task}",
                               f"spec={batch}/inputs/metric-specs/case", "mode=sim-dr", "backend=mujoco",
                               "training_seed=0", f"seeds=[{','.join(seeds)}]", "workers=5", f"socket={sock}",
                               f"batch={batch}", "name=run-sim-dr", "video.enabled=false"],
                              env=env, stdout=log, stderr=subprocess.STDOUT)
    while not os.path.exists(sock):
        if server.poll() is not None:
            raise SystemExit(f"evaluate-server exited early, see {log.name}")
        time.sleep(0.5)
    cmd_control(argparse.Namespace(socket=sock, plan=str(plan)))
    server.wait()
    out = run(bench, "score-evaluation", "--run", f"{batch}/rollouts/run-sim-dr",
              "--spec", f"{batch}/inputs/metric-specs/case", "--batch", batch)
    print(out)
    print(f"BATCH={batch}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("plan")
    a.add_argument("--task", required=True)
    a.add_argument("--out", default=str(HERE / "plan.npz"))
    a.set_defaults(func=cmd_plan)
    a = sub.add_parser("control")
    a.add_argument("--socket", required=True)
    a.add_argument("--plan", default=str(HERE / "plan.npz"))
    a.set_defaults(func=cmd_control)
    a = sub.add_parser("evaluate")
    a.add_argument("--task", required=True)
    a.add_argument("--root", required=True)
    a.add_argument("--plan", default=str(HERE / "plan.npz"))
    a.add_argument("--label", default="release")
    a.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102, 103, 104])
    a.add_argument("--bench-bin", default=None)
    a.set_defaults(func=cmd_evaluate)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
