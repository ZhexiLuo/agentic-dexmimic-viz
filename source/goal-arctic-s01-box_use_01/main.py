import argparse
import hashlib
from pathlib import Path
import socket

import mujoco as mj
import numpy as np
from h2r_io.client import receive, send, start_request
from plan import build

PERIOD = 3


def sample(path: np.ndarray, tick: float) -> np.ndarray:
    i, t = divmod(max(0, tick), 10)
    i = min(int(i), len(path) - 2)
    x = path[i] + (path[i + 1] - path[i]) * (t / 10)
    x[:, 3:7] /= np.linalg.norm(x[:, 3:7], axis=1, keepdims=True)
    return x


def control(frame: dict, q: np.ndarray, a: np.ndarray) -> np.ndarray:
    tick = frame["tick"]
    x = np.array(frame["robot_q"]).reshape(2, 29)
    ref = sample(q, tick - 5)
    act = sample(a, tick + 3)
    act[:, :3] += 2.4 * (ref[:, :3] - x[:, :3])
    for j in range(2):
        diff = np.empty(3)
        mj.mju_subQuat(diff, ref[j, 3:7], x[j, 3:7])
        mj.mju_quatIntegrate(act[j, 3:7], diff, 2.3)
    return act


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    q, a = build(args.task)
    from predict import Planner

    planner = Planner(args.task, q, a)
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)

        def named(x: np.ndarray) -> dict:
            return dict(
                zip(
                    hello["joint_names"],
                    [v for hand in x.tolist() for v in [hand[:7], *hand[7:]]],
                )
            )

        initial = {e["episode_id"]: named(q[0]) for e in hello["episodes"]}
        send(
            stream,
            start_request(
                hello,
                method="box-ik",
                controller={"plan_sha256": hashlib.sha256(a.tobytes()).hexdigest()},
                initial_robot=initial,
                control_dt_s=PERIOD * hello["dt_s"],
                bodies=["object_bottom"],
            ),
        )
        while not (state := receive(stream))["done"]:
            active = [e for e in state["episodes"] if not e["done"]]
            tick = active[0]["tick"]
            interval = 30 if 7020 <= tick < 8100 else 60
            if 1740 <= tick < 8280 and tick % interval == 0:
                planner.update(active)
            commands = {
                e["episode_id"]: dict(
                    tick=e["tick"],
                    joint_targets=named(planner.apply(e, control(e, q, a))),
                )
                for e in state["episodes"]
                if not e["done"]
            }
            send(stream, dict(type="step", commands=commands))
        for e in state["episodes"]:
            print(e["episode_id"], e["tick"], e["reason"], e.get("detail"))


if __name__ == "__main__":
    main()
