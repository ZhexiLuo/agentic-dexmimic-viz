import argparse
import hashlib
from pathlib import Path
import socket

from h2r_io.client import receive, send, start_request

from grasp import Planner
from trajectory import plan


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--socket', required=True)
    parser.add_argument('--task', required=True, type=Path)
    args = parser.parse_args()
    p = Planner(args.task)
    init, actions = plan(p)
    names = p.task.robot.semantics['joint_names']

    def named(q):
        return dict(zip(names, [q[:7].tolist(), *q[7:29].tolist(), q[29:36].tolist(), *q[36:].tolist()]))

    digest = hashlib.sha256(init.tobytes() + actions.tobytes()).hexdigest()
    with socket.socket(socket.AF_UNIX) as stream:
        stream.connect(args.socket)
        hello = receive(stream)
        poses = {e['episode_id']: named(init) for e in hello['episodes']}
        send(stream, start_request(hello, method='tripod', initial_robot=poses, control_dt_s=.01,
                                   controller={'plan_sha256': digest}))
        frames = receive(stream)
        while not frames['done']:
            send(stream, {'type': 'step', 'commands': {
                f['episode_id']: {'tick': f['tick'], 'joint_targets': named(actions[f['tick'] // 3])}
                for f in frames['episodes'] if not f['done']}})
            frames = receive(stream)
        for f in frames['episodes']:
            print(f['seed'], f['tick'], f['reason'], f.get('detail'))


if __name__ == '__main__':
    main()
