"""Object-aware kinematic retargeting for one DexRetargetBench task, with an official evaluation runner.

Subcommands
  build-plan  Retarget the demo's MANO hands to the robot (per-frame finger IK) and write plan.npz.
  client      Connect a controller to a running `h2r-bench evaluate-server` socket.
  evaluate    Build a batch, freeze the metric spec, declare, run server + client, and score the rollout.

All paths default to files next to this script; the task directory is an input.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

METHOD = "object-aware-retarget"


def bench_executable():
    """The h2r-bench CLI next to the running Python interpreter (the same environment)."""
    candidate = Path(sys.executable).with_name("h2r-bench")
    return str(candidate) if candidate.exists() else "h2r-bench"


def cmd_build_plan(args):
    import numpy as np
    from build_plan import build

    plan, stats = build(args.task, depth={"left": args.depth_left, "right": args.depth_right}, verbose=False)
    np.savez_compressed(args.output, **plan)
    Path(args.output).with_name(Path(args.output).stem + "_stats.json").write_text(json.dumps(stats, indent=2))
    print("wrote", args.output)


def cmd_client(args):
    from policy_client import run

    run(args.socket, args.task, args.plan, args.method, json.loads(args.options))


def run_command(command, **kwargs):
    print("+", " ".join(str(c) for c in command), flush=True)
    return subprocess.run([str(c) for c in command], check=True, text=True, capture_output=True, **kwargs).stdout.strip()


def cmd_evaluate(args):
    bench = bench_executable()
    task = str(Path(args.task).resolve())
    root = Path(args.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    batch = run_command([bench, "create-evaluation-batch", "--label", args.label, "--root", root]).splitlines()[-1]
    spec_name = "case"
    run_command([bench, "prepare-metrics", f"task={task}", f"batch={batch}", f"name={spec_name}"])
    seeds = [str(s) for s in args.seeds]
    run_command([bench, "declare-evaluation", "--batch", batch, "--method", args.method, "--case", args.case,
                 "--task", task, "--spec", f"inputs/metric-specs/{spec_name}", "--run-prefix", args.run_prefix,
                 "--backend", "mujoco", "--modes", args.mode, "--seeds", *seeds, "--training-seed", "0"])
    name = f"{args.run_prefix}-{args.mode}"
    sock = f"/tmp/h2r_{uuid.uuid4().hex[:10]}.sock"
    log_dir = Path(batch) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    server_log = open(log_dir / f"{name}.server.log", "w")
    server = subprocess.Popen([bench, "evaluate-server", f"task={task}", f"spec={batch}/inputs/metric-specs/{spec_name}",
                               f"mode={args.mode}", "backend=mujoco", "training_seed=0",
                               f"seeds=[{','.join(seeds)}]", f"workers={args.workers}", f"socket={sock}",
                               f"batch={batch}", f"name={name}", "video.enabled=false"],
                              stdout=server_log, stderr=subprocess.STDOUT)
    try:
        for _ in range(1200):
            if os.path.exists(sock) or server.poll() is not None:
                break
            time.sleep(0.1)
        if not os.path.exists(sock):
            raise RuntimeError(f"evaluate-server did not open {sock}; see {log_dir}")
        client = subprocess.run([sys.executable, str(HERE / "main.py"), "client", "--socket", sock, "--task", task,
                                 "--plan", args.plan, "--method", args.method, "--options", args.options],
                                capture_output=True, text=True)
        (log_dir / f"{name}.client.log").write_text(client.stdout + client.stderr)
        server.wait(timeout=1800)
    finally:
        if server.poll() is None:
            server.terminate()
        server_log.close()
        if os.path.exists(sock):
            os.unlink(sock)
    run_command([bench, "score-evaluation", "--run", f"{batch}/rollouts/{name}",
                 "--spec", f"{batch}/inputs/metric-specs/{spec_name}", "--batch", batch, "--name", f"{name}-scores"])
    run_command([bench, "summarize-evaluations", "--batch", batch])
    print(json.dumps({"batch": batch, "run": f"{batch}/rollouts/{name}", "scores": f"{batch}/reports/{name}-scores"},
                     indent=1))
    summary = []
    for seed in args.seeds:
        metrics = json.loads((Path(batch) / "reports" / f"{name}-scores" / f"seed-{seed}" / "metrics.json").read_text())
        m = metrics["metrics"]
        summary.append({"seed": seed, "success": m["success_rate_pct"]["value"] == 100.0,
                        "success_rate_pct": m["success_rate_pct"]["value"],
                        "object_success_rate_pct": m["object_success_rate_pct"]["value"],
                        "add_auc_10_pct": m["add_auc_10_pct"]["value"]})
    print(json.dumps(summary, indent=1))
    if args.copy_results:
        copy_results(Path(batch), name, Path(args.copy_results))


def copy_results(batch, name, destination):
    """Copy the official per-seed scores, the run report and the rollout into the release results folder."""
    destination.mkdir(parents=True, exist_ok=True)
    scores = destination / "reports" / "scores"
    if scores.exists():
        shutil.rmtree(scores)
    shutil.copytree(batch / "reports" / f"{name}-scores", scores)
    summaries = [p for p in (batch / "reports").iterdir() if p.is_dir() and (p / "summary.json").exists()]
    for report in summaries:
        target = destination / "reports" / "summary" / report.name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(report, target)
    rollout = destination / "rollouts" / name
    if rollout.exists():
        shutil.rmtree(rollout)
    shutil.copytree(batch / "rollouts" / name, rollout)
    shutil.copy(batch / "evaluation_set.json", destination / "evaluation_set.json")
    specs = destination / "metric-spec"
    if specs.exists():
        shutil.rmtree(specs)
    shutil.copytree(batch / "inputs" / "metric-specs" / "case", specs)
    logs = destination / "logs"
    logs.mkdir(exist_ok=True)
    for log in (batch / "logs").glob(f"{name}.*.log"):
        shutil.copy(log, logs / log.name)
    print("copied results to", destination)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build-plan", help="retarget the demo hands into plan.npz")
    p.add_argument("--task", required=True)
    p.add_argument("--output", default=str(HERE / "plan.npz"))
    p.add_argument("--depth-left", type=float, default=0.0, help="left fingertip target depth inside the mug (m)")
    p.add_argument("--depth-right", type=float, default=0.01, help="right fingertip target depth inside the mug (m)")
    p.set_defaults(func=cmd_build_plan)

    p = sub.add_parser("client", help="drive a running evaluate-server")
    p.add_argument("--socket", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--plan", default=str(HERE / "plan.npz"))
    p.add_argument("--method", default=METHOD)
    p.add_argument("--options", default="{}")
    p.set_defaults(func=cmd_client)

    p = sub.add_parser("evaluate", help="official batch: spec, declaration, server, client, scores")
    p.add_argument("--task", required=True)
    p.add_argument("--root", required=True, help="directory in which the evaluation batch is created")
    p.add_argument("--mode", default="sim-dr", choices=["sim", "sim-dr"])
    p.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102, 103, 104])
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--plan", default=str(HERE / "plan.npz"))
    p.add_argument("--method", default=METHOD)
    p.add_argument("--options", default="{}")
    p.add_argument("--case", default="hot3d/P0011_cd22f5e0_seg006/vw_free_sharpa_wave")
    p.add_argument("--run-prefix", default="release")
    p.add_argument("--label", default="release")
    p.add_argument("--copy-results", default=None, help="copy scores and rollout into this results folder")
    p.set_defaults(func=cmd_evaluate)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
