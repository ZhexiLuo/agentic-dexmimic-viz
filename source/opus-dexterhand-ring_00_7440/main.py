"""DexRetargetBench controller: human hand retargeting by inverse kinematics with tracking feedback.

Usage (start `h2r-bench evaluate-server` first, then run this in the same user account):

    python main.py --socket /tmp/h2r-ring.sock --task <task package> --method dexterous-ik
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import h2r_io
from policy import Policy
import controller


def parse_params(items):
    params = {}
    for item in items or ():
        key, _, value = item.partition("=")
        params[key] = json.loads(value) if value[:1] in "[-{0123456789" else value
    return params


def load_surface_points(spec):
    if spec is None:
        return None
    path = os.path.join(spec, "surface_points.npz")
    if not os.path.isfile(path):
        return None
    with np.load(path) as data:
        return np.asarray(data["points"], dtype=float)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--socket", required=True, help="socket path given to evaluate-server")
    parser.add_argument("--task", required=True, help="task package the server runs")
    parser.add_argument("--method", default="dexterous-ik", help="method identity recorded in the rollout")
    parser.add_argument("--control-hz", type=float, default=300.0, help="control rate (must divide the physics step)")
    parser.add_argument("--param", action="append", metavar="KEY=VALUE", help="policy parameter override")
    parser.add_argument("--spec", help="metric spec directory, used only for local diagnostics")
    parser.add_argument("--diagnostics", help="write a diagnostics npz here")
    args = parser.parse_args(argv)

    task = h2r_io.load_task(args.task)
    policy = Policy(task, parse_params(args.param))
    policy.enable_diagnostics(load_surface_points(args.spec), args.diagnostics)
    controller_info = {"entry": "main.py", "sha256": sha256_tree(os.path.dirname(os.path.abspath(__file__))),
                       "control_hz": args.control_hz, "parameters": policy.params,
                       "reference": "human MANO wrist pose + keypoint IK"}
    frames = controller.run(args.socket, args.method, controller_info, policy, 1.0 / args.control_hz)
    for episode in frames["episodes"]:
        print(f"episode {episode['episode_id']} (seed {episode['seed']}): "
              f"{episode.get('reason')} at tick {episode['tick']}")
    return 0


def sha256_tree(directory):
    digest = hashlib.sha256()
    for name in sorted(os.listdir(directory)):
        if name.endswith(".py"):
            with open(os.path.join(directory, name), "rb") as handle:
                digest.update(name.encode())
                digest.update(handle.read())
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
