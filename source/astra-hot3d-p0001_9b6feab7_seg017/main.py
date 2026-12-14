"""Socket client for the bimanual turn."""

import argparse
import hashlib
import socket
import sys
from contextlib import closing, nullcontext

import h2r_io
from h2r_io.client import receive, send, start_request
from plan import commands
from transport import Pipes


def named(names: list[str], q) -> dict:
    values = [q[:7].tolist(), *q[7:29], q[29:36].tolist(), *q[36:]]
    return dict(zip(names, values))


def connection(args):
    if args.pipes:
        return nullcontext(Pipes(sys.stdin.buffer, sys.stdout.buffer))
    stream = socket.socket(socket.AF_UNIX)
    stream.connect(args.socket)
    return closing(stream)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--socket")
    parser.add_argument("--pipes", action="store_true")
    args = parser.parse_args()
    path, ctrl = commands(h2r_io.load_task(args.task))
    with connection(args) as stream:
        hello = receive(stream)
        names = hello["joint_names"]
        initial = {e["episode_id"]: named(names, path[0]) for e in hello["episodes"]}
        send(
            stream,
            start_request(
                hello,
                method="edge-turn",
                controller={"plan_sha256": hashlib.sha256(ctrl.tobytes()).hexdigest()},
                initial_robot=initial,
                control_dt_s=hello["dt_s"],
                bodies=["object_target"],
            ),
        )
        while not (msg := receive(stream))["done"]:
            output = {}
            for state in msg["episodes"]:
                if state["done"]:
                    continue
                k = state["tick"]
                targets = ctrl[k + 1]
                output[state["episode_id"]] = {"tick": k, "joint_targets": named(names, targets)}
            send(stream, {"type": "step", "commands": output})
        for state in msg["episodes"]:
            print(state["seed"], state["reason"], state["tick"], file=sys.stderr)


if __name__ == "__main__":
    main()
