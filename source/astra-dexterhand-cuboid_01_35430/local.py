"""Local transport for hosts that disallow AF_UNIX bind."""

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
from pipe_io import Pipe


def run(cfg):
    value = resolve_config(cfg)
    declaration = declared_run(value["batch"], value["name"])
    path, task = load_task(Path(value["task"]), physics_hz=value["physics_hz"])
    check_declared_run(declaration, task, value, training_seed=value["training_seed"], seeds=value["seeds"])
    _, spec = load_spec(value["spec"], path)
    batch = Episodes(
        path,
        task,
        value["backend"],
        value["seeds"],
        Path(value["output"]),
        metric_spec=spec,
        training_seed=value["training_seed"],
        evaluation_config=value,
        method=declaration["method"],
    )
    try:
        command = [sys.executable, str(Path(__file__).with_name("main.py")), "--task", str(path), "--pipe"]
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0) as process:
            exchange(batch, Pipe(process.stdout, process.stdin, value["timeout_s"]))
    except BaseException as exc:
        batch.fail_remaining("runtime_error", str(exc))
        raise
    finally:
        batch.close()
    print(summary_line(batch.manifest))


def exchange(batch, connection):
    send(connection, batch.hello())
    while not all(batch.done):
        start = time.monotonic()
        request = receive(connection)
        if batch.started:
            batch.step_wait_s += time.monotonic() - start
            response = batch.step(request)
        else:
            batch.start_wait_s += time.monotonic() - start
            response = batch.start(request)
        payload = encode(response)
        batch.log_frames(payload)
        send(connection, payload)


if __name__ == "__main__":
    run_hydra("evaluate-server", config_directory() / "evaluation", "evaluate", run, sys.argv[1:])
