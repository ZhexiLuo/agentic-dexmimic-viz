import argparse
import socket

import numpy as np
from h2r_io.client import receive, send, start_request
from plan import R, build, quat, rotation


def command(plan, frame):
    t = frame["tick"]
    p = plan[t]
    # Compare delayed wrist measurements to a reference 5 ticks in the past.
    past = plan[max(0, t - 5)]
    q = np.reshape(frame["robot_q"], (2, 29))
    dq = np.reshape(frame["robot_dq"], (2, 28))
    y = p[:, :29].copy()
    force = (
        3.35 * p[:, 35:38]
        + 62.4 * p[:, 29:32]
        + 1100 * (past[:, :3] - q[:, :3])
        + 45 * (past[:, 29:32] - dq[:, :3])
    )
    force[0, 2] += 2.95 * np.clip(min(t / 170, (1720 - t) / 40), 0, 1)
    force[1, 2] += 2.95 * np.clip(min((t - 1650) / 70, (1960 - t) / 60), 0, 1)
    y[:, :3] += force / 300
    r = rotation(p[:, 3:7])
    err = (rotation(past[:, 3:7]) * rotation(q[:, 3:7]).inv()).as_rotvec()
    w = rotation(q[:, 3:7]).apply(dq[:, 3:6])
    torque = 0.215 * p[:, 38:41] + 4.07 * p[:, 32:35] + 60 * err + 2.9 * (past[:, 32:35] - w)
    # Stay on the short arc of the simulated rotational spring.
    torque /= np.maximum(1, np.linalg.norm(torque, axis=1)[:, None] / 57)
    y[:, 3:7] = quat(R.from_rotvec(torque / 20) * r)
    y[:, 7:] += p[:, 41:] * 0.042
    return y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    parser.add_argument("--task", required=True)
    args = parser.parse_args()
    plan = build(args.task)
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)

        def named(y):
            return dict(
                zip(hello["joint_names"], [v for hand in y for v in [hand[:7].tolist(), *hand[7:].tolist()]])
            )

        pose = named(plan[0, :, :29])
        send(
            stream,
            start_request(
                hello,
                method="cup",
                controller={"name": "cup"},
                control_dt_s=hello["dt_s"],
                initial_robot={e["episode_id"]: pose for e in hello["episodes"]},
                bodies=["object_target"],
            ),
        )
        frames = receive(stream)
        while not frames["done"]:
            send(
                stream,
                {
                    "type": "step",
                    "commands": {
                        f["episode_id"]: {"tick": f["tick"], "joint_targets": named(command(plan, f))}
                        for f in frames["episodes"]
                        if not f["done"]
                    },
                },
            )
            frames = receive(stream)
        print(frames)


if __name__ == "__main__":
    main()
