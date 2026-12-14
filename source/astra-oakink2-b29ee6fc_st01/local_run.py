"""Run the benchmark episode API over a private pair of anonymous pipes."""

import subprocess
import sys
from pathlib import Path

from h2r_bench.config import config_directory
from h2r_bench.evaluation.cli import resolve_config, summary_line
from h2r_bench.evaluation.declaration import check_declared_run, declared_run
from h2r_bench.evaluation.episode import Episodes
from h2r_bench.evaluation.protocol import encode, receive, send
from h2r_bench.evaluation.scoring import load_spec
from h2r_bench.evaluation.task import load_task
from h2r_bench.hydra_cli import run_hydra
from main import Pipe


def run(cfg):
    config = resolve_config(cfg)
    task_path, task = load_task(Path(config["task"]), physics_hz=config["physics_hz"])
    declaration = declared_run(config["batch"], config["name"])
    seeds = config["seeds"]
    check_declared_run(
        declaration, task, config, training_seed=config["training_seed"], seeds=seeds
    )
    _, spec = load_spec(config["spec"], task_path)
    command = [sys.executable, str(Path(__file__).with_name("main.py"))]
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as process:
        server = Pipe(process.stdout, process.stdin)
        episodes = Episodes(
            task_path,
            task,
            config["backend"],
            seeds,
            Path(config["output"]),
            metric_spec=spec,
            training_seed=config["training_seed"],
            evaluation_config=config,
            method=declaration["method"],
        )
        try:
            send(server, episodes.hello())
            while not all(episodes.done):
                message = receive(server)
                frames = (
                    episodes.step(message)
                    if episodes.started
                    else episodes.start(message)
                )
                data = encode(frames)
                episodes.log_frames(data)
                send(server, data)
        finally:
            process.stdin.close()
            episodes.close()
            process.wait()
    print(summary_line(episodes.manifest))


if __name__ == "__main__":
    run_hydra(
        "evaluate-server",
        config_directory() / "evaluation",
        "evaluate",
        run,
        sys.argv[1:],
    )
