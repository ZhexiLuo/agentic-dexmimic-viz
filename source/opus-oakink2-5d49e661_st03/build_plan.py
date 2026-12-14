"""Rebuild assets/plan.npz from the task and assets/params.json (the offline IK plan used by main.py).

    python build_plan.py --task <task dir> [--params assets/params.json] [--output assets/plan.npz]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import h2r_io  # noqa: E402
import plan as PL  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--task', required=True)
    ap.add_argument('--params', default=os.path.join(HERE, 'assets', 'params.json'))
    ap.add_argument('--output', default=os.path.join(HERE, 'assets', 'plan.npz'))
    args = ap.parse_args()
    task = h2r_io.load_task(args.task)
    contact = json.load(open(args.params)).get('contact')
    arrays = PL.build_plan(task, contact)
    np.savez(args.output, **arrays)
    print('wrote', args.output)


if __name__ == '__main__':
    main()
