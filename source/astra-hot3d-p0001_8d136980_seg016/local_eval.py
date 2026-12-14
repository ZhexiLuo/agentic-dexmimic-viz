"""Use the benchmark episode API with a separate controller on anonymous pipes."""

import subprocess
import sys
import time
from pathlib import Path

from h2r_bench.evaluation.cli import config_directory, resolve_config, run_hydra
from h2r_bench.evaluation.declaration import check_declared_run, declared_run
from h2r_bench.evaluation.episode import Episodes
from h2r_bench.evaluation.protocol import encode, receive, send
from h2r_bench.evaluation.scoring import load_spec
from h2r_bench.evaluation.task import load_task


class Pipe:
    def __init__(self, process):
        self.process = process

    def recv(self, count):
        return self.process.stdout.read(count)

    def sendall(self, data):
        self.process.stdin.write(data)
        self.process.stdin.flush()


def run(cfg):
    c = resolve_config(cfg)
    path, task = load_task(Path(c["task"]), physics_hz=c["physics_hz"])
    decl = declared_run(c["batch"], c["name"])
    check_declared_run(decl, task, c, training_seed=c["training_seed"], seeds=c["seeds"])
    _, spec = load_spec(c["spec"], path)
    batch = Episodes(
        path,
        task,
        c["backend"],
        c["seeds"],
        Path(c["output"]),
        metric_spec=spec,
        training_seed=c["training_seed"],
        evaluation_config=c,
        method=decl["method"],
    )
    client = [sys.executable, str(Path(__file__).with_name("main.py")), "--task", str(path)]
    with subprocess.Popen(client, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        stream = Pipe(process)
        try:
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
        finally:
            batch.close()


if __name__ == "__main__":
    run_hydra("evaluate-server", config_directory() / "evaluation", "evaluate", run, sys.argv[1:])
