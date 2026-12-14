import argparse
import hashlib
import socket
from pathlib import Path

import h2r_io
import mujoco as mj
from h2r_io.client import receive, send, start_request
from plan import Hand, commands, left, right


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    model = mj.MjModel.from_xml_path(str(task.scene_xml))
    targets = {}
    for side, plan in (("left", left), ("right", right)):
        hand = Hand(model, side)
        trajectory = commands(plan(hand, task.demo), hand)
        names = task.robot.semantics["hands"][side]
        targets[names["arm"]["joints"][0]] = trajectory[:, :7].tolist()
        for i, name in enumerate(names["fingers"]["joints"]):
            targets[name] = trajectory[:, i + 7].tolist()

    def pose(i):
        return {name: values[i] for name, values in targets.items()}

    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.read_bytes())
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        send(
            stream,
            start_request(
                hello,
                method="tripod",
                controller={"source_sha256": digest.hexdigest()},
                initial_robot={e["episode_id"]: pose(0) for e in hello["episodes"]},
                control_dt_s=hello["dt_s"],
            ),
        )
        frames = receive(stream)
        while not frames["done"]:
            send(
                stream,
                {
                    "type": "step",
                    "commands": {
                        ep["episode_id"]: {
                            "tick": ep["tick"],
                            "joint_targets": pose(ep["tick"] + 1),
                        }
                        for ep in frames["episodes"]
                        if not ep["done"]
                    },
                },
            )
            frames = receive(stream)
        for ep in frames["episodes"]:
            print(ep["seed"], ep["tick"], ep["reason"])


if __name__ == "__main__":
    main()
