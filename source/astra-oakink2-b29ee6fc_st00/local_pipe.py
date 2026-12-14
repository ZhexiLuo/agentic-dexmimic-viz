"""Connect two local processes by pipes when the sandbox forbids Unix sockets."""

import os
import runpy
import select
import shutil
import socket
import subprocess
import sys
from pathlib import Path


class Connection:
    def __init__(self, process):
        self.process = process

    def settimeout(self, timeout):
        self.timeout = timeout

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.process.stdin.close()

    def sendall(self, data):
        self.process.stdin.write(data)
        self.process.stdin.flush()

    def recv(self, size):
        pipe = self.process.stdout
        if not select.select([pipe], [], [], self.timeout)[0]:
            raise TimeoutError()
        return os.read(pipe.fileno(), size)


def main():
    cli = shutil.which("h2r-bench")
    task, *options = sys.argv[1:]
    handle = str(Path.cwd() / f".tripod-{os.getpid()}")
    command = [
        sys.executable,
        "-u",
        str(Path(__file__).with_name("main.py")),
        "--task",
        task,
        "--stdio",
    ]

    class PipeListener(socket.socket):
        def bind(self, address):
            if address == handle:
                Path(handle).touch(mode=0o600, exist_ok=False)
                self.use_pipe = True
                return
            super().bind(address)

        def listen(self, backlog=1):
            if not getattr(self, "use_pipe", False):
                super().listen(backlog)

        def accept(self):
            if getattr(self, "use_pipe", False):
                return Connection(controller), ""
            return super().accept()

    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as controller:
        socket.socket = PipeListener
        sys.argv = [
            cli,
            "evaluate-server",
            f"task={task}",
            f"socket={handle}",
            *options,
        ]
        runpy.run_path(cli, run_name="__main__")


if __name__ == "__main__":
    main()
