import argparse
import hashlib
import socket
import sys
from pathlib import Path

import numpy as np
from h2r_io.client import receive, send, start_request


class Pipe:
    def __init__(self, reader, writer):
        self.recv = reader.read
        self.writer = writer

    def sendall(self, data):
        self.writer.write(data)
        self.writer.flush()


def named(joints, pose):
    values = []
    for hand in pose.tolist():
        values.extend([hand[:7], *hand[7:]])
    return dict(zip(joints, values))


def run(sock):
    path = Path(__file__).with_name("motion.npz")
    plan = np.load(path)
    target = plan["target"]
    hello = receive(sock)
    names = hello["joint_names"]
    initial = named(names, plan["initial"])
    send(
        sock,
        start_request(
            hello,
            method="handle",
            controller={"sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
            initial_robot={e["episode_id"]: initial for e in hello["episodes"]},
            control_dt_s=hello["dt_s"] * 2,
        ),
    )
    while not (frames := receive(sock))["done"]:
        commands = {}
        for e in frames["episodes"]:
            if not e["done"]:
                i = e["tick"]
                commands[e["episode_id"]] = {
                    "tick": i,
                    "joint_targets": named(names, target[i]),
                }
        send(sock, {"type": "step", "commands": commands})
    for e in frames["episodes"]:
        print(e["seed"], e["reason"], e["tick"], file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket")
    if (args := parser.parse_args()).socket:
        with socket.socket(socket.AF_UNIX) as sock:
            sock.connect(args.socket)
            run(sock)
    else:
        run(Pipe(sys.stdin.buffer, sys.stdout.buffer))
