"""Local pipe transport for environments without Unix socket binding."""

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


class Stream:
    def __init__(self, client: Popen):
        self.client = client

    def sendall(self, data: bytes) -> None:
        self.client.stdin.write(data)
        self.client.stdin.flush()

    def recv(self, count: int) -> bytes:
        return self.client.stdout.read(count)


def run(cfg) -> None:
    config = resolve_config(cfg)
    path, task = load_task(Path(config["task"]), physics_hz=config["physics_hz"])
    declaration = declared_run(config["batch"], config["name"])
    check_declared_run(declaration, task, config, training_seed=None, seeds=config["seeds"])
    _, spec = load_spec(config["spec"], path)
    episodes = Episodes(
        path,
        task,
        config["backend"],
        config["seeds"],
        Path(config["output"]),
        metric_spec=spec,
        training_seed=None,
        evaluation_config=config,
        method=declaration["method"],
    )
    try:
        with Popen(
            [sys.executable, Path(__file__).with_name("main.py")], stdin=PIPE, stdout=PIPE
        ) as client:
            stream = Stream(client)
            send(stream, episodes.hello())
            while not all(episodes.done):
                start = time.monotonic()
                request = receive(stream)
                if episodes.started:
                    episodes.step_wait_s += time.monotonic() - start
                    response = episodes.step(request)
                else:
                    episodes.start_wait_s += time.monotonic() - start
                    response = episodes.start(request)
                payload = encode(response)
                episodes.log_frames(payload)
                send(stream, payload)
    except BaseException as error:
        episodes.fail_remaining("runtime_error", str(error))
        raise
    finally:
        episodes.close()
    print(summary_line(episodes.manifest))


if __name__ == "__main__":
    run_hydra("evaluate-server", config_directory() / "evaluation", "evaluate", run, sys.argv[1:])
