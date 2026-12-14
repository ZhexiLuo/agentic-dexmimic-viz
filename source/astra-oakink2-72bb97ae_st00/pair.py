"""Run the benchmark Episodes API over subprocess pipes."""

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


class Pipes:
    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer

    def recv(self, n):
        return self.reader.read(n)

    def sendall(self, data):
        self.writer.write(data)
        self.writer.flush()


def exchange(batch: Episodes, stream: Pipes) -> None:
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


def run(cfg) -> None:
    value = resolve_config(cfg)
    path, task = load_task(Path(value["task"]), physics_hz=value["physics_hz"])
    declaration = declared_run(value["batch"], value["name"])
    check_declared_run(
        declaration, task, value, training_seed=value["training_seed"], seeds=value["seeds"]
    )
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
    script = Path(__file__).with_name("main.py")
    with subprocess.Popen(
        [sys.executable, script, "--task", path, "--stdio"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as process:
        try:
            exchange(batch, Pipes(process.stdout, process.stdin))
        except BaseException as error:
            batch.fail_remaining("runtime_error", str(error))
            raise
        finally:
            process.stdin.close()
            batch.close()
        process.wait()
    print(summary_line(batch.manifest))


if __name__ == "__main__":
    run_hydra("evaluate-server", config_directory() / "evaluation", "evaluate", run, sys.argv[1:])
