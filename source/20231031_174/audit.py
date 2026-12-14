import json,sys
from build import *
def unpack(n):
    folder=Path((base/'logs'/n).read_text().splitlines()[0])
    for seed in range(100,105):
        path=folder/'rollouts/tracking-sim-dr'/f'seed-{seed}'/'physical.npz'
        z=np.load(path)
        metrics=json.loads((folder/'reports/scores'/f'seed-{seed}'/'metrics.json').read_text())
        print(seed,metrics.get('success'),str(metrics.get('first_failure'))[:180])
        assert np.array_equal(z["tick"],np.arange(120)*10), z["tick"]
        yield np.column_stack([z['object_tool_pose'],z['object_target_pose'],z['robot_q']])
if __name__=='__main__':
    for idx,state in enumerate(unpack(sys.argv[1])):
        print(idx+100,state.shape)
        np.save(base/'logs'/f'{sys.argv[1]}-{idx}.npy',state)
        if idx==0:report(state)

