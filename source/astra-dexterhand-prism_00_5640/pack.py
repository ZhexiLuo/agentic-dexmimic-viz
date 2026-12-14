"""Combine the coarse solution with individually refined scenario trajectories."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np


def pack(base: Path, refinements: list[str], output: Path) -> None:
    coarse = np.load(base)
    seeds = np.arange(100, 105)
    actions = coarse["actions"][:1198]
    for entry in refinements:
        seed, path = entry.split("=", 1)
        actions[:, seeds == int(seed)] = np.load(path)["actions"][:1198]
    np.savez_compressed(output, initial=coarse["initial"], seeds=seeds, actions=actions)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("refinements", nargs="+")
    parser.add_argument("--output", type=Path, default=Path("actions.npz"))
    args = parser.parse_args()
    pack(args.base, args.refinements, args.output)
