"""Run benchmark Episodes across local pipes in restricted environments."""

import subprocess
import sys
import time
from pathlib import Path

from h2r_bench.evaluation.cli import (
    config_directory,
    resolve_config,
    run_hydra,
    summary_line,
)
from h2r_bench.evaluation.declaration import check_declared_run, declared_run
from h2r_bench.evaluation.episode import Episodes
from h2r_bench.evaluation.protocol import encode, receive, send
from h2r_bench.evaluation.scoring import load_spec
from h2r_bench.evaluation.task import load_task
from pipe_stream import PipeStream


def run(cfg):
    config = resolve_config(cfg)
    declaration = declared_run(config["batch"], config["name"])
    path, task = load_task(Path(config["task"]), physics_hz=config["physics_hz"])
    check_declared_run(declaration, task, config, training_seed=None, seeds=config["seeds"])
    _, spec = load_spec(config["spec"], path)
    batch = Episodes(
        path,
        task,
        config["backend"],
        config["seeds"],
        Path(config["output"]),
        metric_spec=spec,
        evaluation_config=config,
        method=declaration["method"],
    )
    command = [
        sys.executable,
        str(Path(__file__).with_name("main.py")),
        "--task",
        str(path),
        "--stdio",
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as controller:
        server = PipeStream(controller.stdout, controller.stdin)
        send(server, batch.hello())
        while not all(batch.done):
            start = time.monotonic()
            request = receive(server)
            if batch.started:
                batch.step_wait_s += time.monotonic() - start
                response = batch.step(request)
            else:
                batch.start_wait_s += time.monotonic() - start
                response = batch.start(request)
            payload = encode(response)
            batch.log_frames(payload)
            send(server, payload)
        batch.close()
        print(summary_line(batch.manifest))
        controller.wait()


if __name__ == "__main__":
    run_hydra("evaluate-server", config_directory() / "evaluation", "evaluate", run, sys.argv[1:])
