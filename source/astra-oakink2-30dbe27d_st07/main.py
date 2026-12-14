import argparse
import hashlib
import socket
from pathlib import Path
import h2r_io
from h2r_io.client import receive, send, start_request
from plan import generate


def named(names, q) -> dict:
    return dict(zip(names, [q[:7].tolist(), *q[7:29].tolist(), q[29:36].tolist(), *q[36:].tolist()]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    start, trajectory = generate(task)
    digest = hashlib.sha256(start.tobytes() + trajectory.tobytes()).hexdigest()
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        initial = {e["episode_id"]: named(names, start) for e in hello["episodes"]}
        send(
            stream,
            start_request(
                hello,
                method="pinch",
                controller={"plan_sha256": digest},
                initial_robot=initial,
                control_dt_s=1 / 30,
            ),
        )
        while True:
            frames = receive(stream)
            if frames["done"]:
                print([(f["seed"], f.get("reason"), f["tick"]) for f in frames["episodes"]])
                break
            commands = {}
            for f in frames["episodes"]:
                if not f["done"]:
                    q = trajectory[round(f["time_s"] * 30)]
                    commands[f["episode_id"]] = {"tick": f["tick"], "joint_targets": named(names, q)}
            send(stream, {"type": "step", "commands": commands})


if __name__ == "__main__":
    main()
