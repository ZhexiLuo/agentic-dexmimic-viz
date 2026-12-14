import argparse
import socket
from hashlib import sha256

import h2r_io
from h2r_io.client import receive, send, start_request
from plan import plan


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    initial, targets = plan(task)
    digest = sha256(initial.tobytes() + targets.tobytes()).hexdigest()
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)

        def named(x):
            values = []
            for hand in x:
                values.append(hand[:7].tolist())
                values.extend(hand[7:].tolist())
            return dict(zip(hello["joint_names"], values))

        start = start_request(
            hello,
            method="temple",
            controller={"plan_sha256": digest},
            initial_robot={e["episode_id"]: named(initial) for e in hello["episodes"]},
            control_dt_s=hello["dt_s"],
        )
        send(stream, start)
        while True:
            msg = receive(stream)
            if msg["type"] == "error":
                raise RuntimeError(msg)
            if msg["done"]:
                print([(e["seed"], e["reason"]) for e in msg["episodes"]])
                return
            cmds = {}
            for e in msg["episodes"]:
                if e["done"]:
                    continue
                i = e["tick"]
                cmds[e["episode_id"]] = {"tick": i, "joint_targets": named(targets[i])}
            send(stream, {"type": "step", "commands": cmds})


if __name__ == "__main__":
    main()
