from pathlib import Path
import os

import numpy as np
import h2r_io

from deploy.main import targets

task = h2r_io.load_task(os.environ['T'])
print(task.task_id, task.hand_sides)
with np.load('leftdev/run401.npz') as l, np.load('right.npz') as r:
    initial = np.stack([l['initial'],r['initial']])
    controls = np.stack([l['targets'][:1310],r['commands'][:1310]],axis=1)
assert controls.shape == (1310,2,29)
assert np.isfinite(controls).all()
assert np.allclose(np.linalg.norm(controls[:,:,3:7], axis=-1), 1.0)
assert len(targets(list(range(46)), initial)) == 46
np.savez_compressed(Path('deploy/plan.npz'), initial=initial, targets=controls)
