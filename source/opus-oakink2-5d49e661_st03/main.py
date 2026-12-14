"""h2r-bench controller client: plan-tracking retargeting controller for vw_free_sharpa_wave.

    python main.py --socket /tmp/h2r.sock --task <task dir> [--plan plan.npz] [--params params.json]

Builds (or loads) the offline kinematic plan (plan.py: MANO wrist frames + keypoint/contact IK), then runs the
closed-loop controller (controller.py) on the evaluation observations at 30 Hz.
"""
import argparse
import hashlib
import json
import os
import socket
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import h2r_io  # noqa: E402
from h2r_io.client import receive, send  # noqa: E402

import plan as PL  # noqa: E402
from controller import Controller, SIDES  # noqa: E402

METHOD = 'plan-track-ik'
CONTROL_DT = 1.0 / 30.0


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        h.update(f.read())
    return h.hexdigest()


def load_or_build_plan(task, path, contact):
    if path and os.path.isfile(path):
        return dict(np.load(path)), path
    arrays = PL.build_plan(task, contact)
    if path:
        np.savez(path, **arrays)
    return arrays, path


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--socket', required=True)
    ap.add_argument('--task', required=True)
    ap.add_argument('--method', default=METHOD)
    ap.add_argument('--plan', default=os.path.join(HERE, 'assets', 'plan.npz'))
    ap.add_argument('--params', default=os.path.join(HERE, 'assets', 'params.json'))
    args = ap.parse_args()

    task = h2r_io.load_task(args.task)
    config = json.load(open(args.params)) if os.path.isfile(args.params) else {}
    arrays, plan_path = load_or_build_plan(task, args.plan, config.get('contact'))
    ctrl_params = config.get('controller', {})

    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        if hello.get('protocol') != 'h2r-evaluation-v2':
            raise RuntimeError(f"Unsupported protocol {hello.get('protocol')}")
        names = hello['joint_names']
        lo = {n: r[0] for n, r, lim in zip(names, hello['ctrl_range'], hello['ctrl_limited']) if lim}
        hi = {n: r[1] for n, r, lim in zip(names, hello['ctrl_range'], hello['ctrl_limited']) if lim}
        layout = h2r_io.joint_layout(task.robot.semantics)
        wrist_cols = {side: layout[f'{side}_wrist_joint'][0] for side in SIDES}
        dt_phys = hello['dt_s']
        stride = int(round(CONTROL_DT / dt_phys))

        # Object root bodies used by the object-pose feedback (only those the server offers).
        wanted = sorted({fb['body'] for fb in ctrl_params.get('object_feedback', {}).values()} |
                        {'object_o02_0003_00005', 'object_o02_0025_00001'})
        bodies = [b for b in wanted if b in hello['observation']['bodies']]
        controllers = {}
        initial = {}
        for ep in hello['episodes']:
            c = Controller(arrays, names, ctrl_params)
            c.set_gains(task.robot.semantics['pose_servos'])
            controllers[ep['episode_id']] = c
            init = c.initial()
            initial[ep['episode_id']] = {
                n: ([float(x) for x in v] if isinstance(v, np.ndarray) else
                    float(min(max(v, lo[n]), hi[n])) if n in lo else float(v))
                for n, v in init.items()}
        controller_record = {'name': 'main.py', 'plan_sha256': sha256_file(plan_path) if plan_path else None,
                             'params_sha256': sha256_file(args.params) if os.path.isfile(args.params) else None}
        send(stream, {
            'type': 'start', 'task_id': hello['task_id'],
            'binding': {'demo_id': hello['demo_id'], 'robot_id': hello['robot_id'], 'method': args.method,
                        'controller': controller_record},
            'requirements': {'bodies': bodies, 'contacts': False, 'control_dt_s': stride * dt_phys},
            'initial_robot': initial,
        })
        frames = receive(stream)
        if frames.get('type') == 'error':
            raise RuntimeError(frames['message'])
        while not frames['done']:
            commands = {}
            for f in frames['episodes']:
                if f['done']:
                    continue
                c = controllers[f['episode_id']]
                q = f['robot_q']
                obs = {side: np.asarray(q[wrist_cols[side]], float) for side in SIDES}
                t_next = (f['tick'] + stride) * dt_phys
                obj = {b: np.asarray(v[:7], float) for b, v in (f.get('bodies') or {}).items()}
                tg = c.targets(t_next, obs, stride * dt_phys, lo, hi, obj)
                commands[f['episode_id']] = {
                    'tick': f['tick'],
                    'joint_targets': {n: ([float(x) for x in v] if isinstance(v, np.ndarray) else float(v))
                                      for n, v in tg.items()}}
            send(stream, {'type': 'step', 'commands': commands})
            frames = receive(stream)
            if frames.get('type') == 'error':
                raise RuntimeError(frames['message'])
        for f in frames['episodes']:
            print(f"episode {f['episode_id']} seed {f['seed']}: {f.get('reason')} at tick {f['tick']}", flush=True)


if __name__ == '__main__':
    main()
