"""Run the standard Episodes protocol over anonymous pipes."""

import subprocess
import sys
import time
from pathlib import Path

from h2r_bench.config import config_directory
from h2r_bench.evaluation.cli import resolve_config, summary_line
from h2r_bench.evaluation.declaration import check_declared_run, declared_run
from h2r_bench.evaluation.episode import Episodes
from h2r_bench.evaluation.protocol import encode, receive, send
from h2r_bench.evaluation.scoring import load_spec
from h2r_bench.evaluation.task import load_task
from h2r_bench.hydra_cli import run_hydra
from transport import Pipes


def exchange(batch, stream):
    send(stream, batch.hello())
    while not all(batch.done):
        start = time.monotonic()
        request = receive(stream)
        if batch.started:
            batch.step_wait_s += time.monotonic() - start
            response = batch.step(request)
        else:
            batch.start_wait_s += time.monotonic() - start
            response = batch.start(request)
        payload = encode(response)
        batch.log_frames(payload)
        send(stream, payload)


def run(cfg):
    c = resolve_config(cfg)
    declaration = declared_run(c["batch"], c["name"])
    path, task = load_task(Path(c["task"]), physics_hz=c["physics_hz"])
    check_declared_run(declaration, task, c, training_seed=c["training_seed"], seeds=c["seeds"])
    _, spec = load_spec(Path(c["spec"]), path)
    batch = Episodes(
        path,
        task,
        c["backend"],
        c["seeds"],
        Path(c["output"]),
        metric_spec=spec,
        training_seed=c["training_seed"],
        evaluation_config=c,
        method=declaration["method"],
    )
    cmd = [sys.executable, "-u", Path(__file__).with_name("main.py"), "--task", path, "--pipes"]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        exchange(batch, Pipes(proc.stdout, proc.stdin, c["timeout_s"]))
        proc.wait()
    batch.close()
    print(summary_line(batch.manifest))


if __name__ == "__main__":
    run_hydra("evaluate-server", config_directory() / "evaluation", "evaluate", run, sys.argv[1:])
