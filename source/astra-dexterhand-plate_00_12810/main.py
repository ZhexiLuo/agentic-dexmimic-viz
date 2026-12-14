import argparse
import hashlib
import socket
from pathlib import Path

import h2r_io
import numpy as np
from h2r_io.client import receive, send, start_request
from motion import plan
from scipy.spatial.transform import Rotation as R


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    task = h2r_io.load_task(args.task)
    initial, command, position, rotation, offset, grasp, nominal = plan(task)
    files = [Path(__file__).with_name(name) for name in ("grasp.py", "motion.py", "main.py")]
    digest = hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        names = hello["joint_names"]
        parked = {names[23]: [0.65, 0.2, 1.05, 1.0, 0.0, 0.0, 0.0], **dict.fromkeys(names[24:], 0.0)}

        def targets(pose: list, fingers: np.ndarray) -> dict:
            return {**parked, names[0]: pose, **dict(zip(names[1:23], fingers.tolist()))}

        pose = targets(initial[:7].tolist(), initial[7:])
        start = start_request(
            hello,
            method="plate-grip",
            controller={"sha256": digest},
            initial_robot={e["episode_id"]: pose for e in hello["episodes"]},
            control_dt_s=hello["dt_s"] * 5,
            bodies=["object_plate"],
        )
        state = {e["episode_id"]: (offset.copy(), grasp) for e in hello["episodes"]}
        send(stream, start)
        while not (frames := receive(stream))["done"]:
            commands = {}
            for frame in frames["episodes"]:
                if frame["done"]:
                    continue
                tick = frame["tick"]
                i = min(tick + 5, len(position) - 1)
                # Estimate slow slip in the wrist frame independently for each episode.
                shift, turn = state[frame["episode_id"]]
                y = np.array(frame["bodies"]["object_plate"])
                w = np.array(frame["robot_q"][:7])
                inv = R.from_quat(w[3:], scalar_first=True).inv()
                shift += 0.038 * (inv.apply(y[:3] - w[:3]) - shift)
                current = inv * R.from_quat(y[3:7], scalar_first=True)
                turn = turn * R.from_rotvec(0.038 * (turn.inv() * current).as_rotvec())
                state[frame["episode_id"]] = (shift, turn)
                correction = grasp * turn.inv()
                drift = offset - correction.apply(shift)
                delta = nominal[i].apply(drift) * 0.32 + rotation[i].apply(drift) * 0.68
                goal = (position[i] + delta).tolist() + (rotation[i] * correction).as_quat(
                    scalar_first=True
                ).tolist()
                commands[frame["episode_id"]] = {"tick": tick, "joint_targets": targets(goal, command)}
            send(stream, {"type": "step", "commands": commands})
        for episode in frames["episodes"]:
            print(episode["seed"], episode["reason"], episode.get("detail"))


if __name__ == "__main__":
    main()
