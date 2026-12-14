"""Iterative learning of the wrist commands against a recorded rollout.

The free wrist is a soft pose servo, so commanding the reference pose directly leaves a lag error of several
centimetres during fast hand motion. This tool reads a recorded rollout, compares the reached wrist pose with the
reference, and folds the (time-advanced) error back into the commands of the next rollout. A few iterations converge
to a command sequence that makes the wrist follow the human reference closely; the result is a static plan again, not
a feedback law.

    python tools/ilc.py --run <rollout> --spec <metric-spec> --plan wrist.npz --output wrist_1.npz --gain 0.9
"""

import argparse

import numpy as np
from scipy.spatial.transform import Rotation

COLUMNS = {"left": 0, "right": 29}   # start column of each wrist pose in the 58-column robot_q


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="Rollout directory of one seed")
    parser.add_argument("--reference", required=True, help="npz with the reference wrist poses (from the plan)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--gain", type=float, default=0.9)
    parser.add_argument("--lead", type=int, default=2, help="Frames the error is advanced by")
    args = parser.parse_args()

    record = np.load(f"{args.run}/physical.npz")
    plan = np.load(args.reference)
    result = {}
    for side, column in COLUMNS.items():
        actual = np.asarray(record["robot_q"])[:, column:column + 7]
        command = np.asarray(plan[f"wrist_{side}"], dtype=float).copy()
        frames = len(command)
        position_error = command[:, :3] - actual[:, :3]
        rotation_error = [Rotation.from_quat(command[i, 3:], scalar_first=True)
                          * Rotation.from_quat(actual[i, 3:], scalar_first=True).inv()
                          for i in range(frames)]
        updated = command.copy()
        for i in range(frames):
            j = min(i + args.lead, frames - 1)
            updated[i, :3] += args.gain * position_error[j]
            rot = rotation_error[j].as_rotvec()
            updated[i, 3:] = (Rotation.from_rotvec(args.gain * rot)
                              * Rotation.from_quat(command[i, 3:], scalar_first=True)).as_quat(scalar_first=True)
            updated[i, 3:] /= np.linalg.norm(updated[i, 3:])
        residual = np.linalg.norm(position_error, axis=1)
        print(f"{side}: position error mean {1000 * residual.mean():.1f} mm, max {1000 * residual.max():.1f} mm")
        result[f"wrist_{side}"] = updated
        result[f"time_s"] = np.asarray(plan["time_s"])
    np.savez(args.output, **result)


if __name__ == "__main__":
    main()
