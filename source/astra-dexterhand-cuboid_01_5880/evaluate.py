"""Run the benchmark Episodes API with a separate client over stdin/stdout."""

import sys
import time
from pathlib import Path
from subprocess import PIPE, Popen

from h2r_bench.config import config_directory
from h2r_bench.evaluation.cli import resolve_config, summary_line
from h2r_bench.evaluation.declaration import check_declared_run, declared_run
from h2r_bench.evaluation.episode import Episodes
from h2r_bench.evaluation.protocol import encode, receive, send
from h2r_bench.evaluation.scoring import load_spec
from h2r_bench.evaluation.task import load_task
from h2r_bench.hydra_cli import run_hydra


def run(cfg):
    v = resolve_config(cfg)
    decl = declared_run(v["batch"], v["name"])
    task_path, task = load_task(Path(v["task"]), physics_hz=v["physics_hz"])
    check_declared_run(
        decl, task, v, training_seed=v["training_seed"], seeds=v["seeds"]
    )
    _, spec = load_spec(v["spec"], task_path)
    batch = Episodes(
        task_path,
        task,
        v["backend"],
        v["seeds"],
        Path(v["output"]),
        metric_spec=spec,
        training_seed=v["training_seed"],
        evaluation_config=v,
        method=decl["method"],
    )
    command = [
        sys.executable,
        str(Path(__file__).with_name("main.py")),
        "--task",
        v["task"],
    ]
    with Popen(command, stdin=PIPE, stdout=PIPE) as child:

        class Stream:
            def recv(self, n):
                return child.stdout.read(n)

            def sendall(self, payload):
                child.stdin.write(payload)
                child.stdin.flush()

        stream = Stream()
        send(stream, batch.hello())
        while not all(batch.done):
            start = time.monotonic()
            request = receive(stream)
            if batch.started:
                batch.step_wait_s += time.monotonic() - start
                frames = batch.step(request)
            else:
                batch.start_wait_s += time.monotonic() - start
                frames = batch.start(request)
            payload = encode(frames)
            batch.log_frames(payload)
            send(stream, payload)
        batch.close()
    print(summary_line(batch.manifest))


if __name__ == "__main__":
    run_hydra(
        "evaluate-server",
        config_directory() / "evaluation",
        "evaluate",
        run,
        sys.argv[1:],
    )
