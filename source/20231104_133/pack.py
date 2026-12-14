import sys
from ik import *
v=np.load(sys.argv[1]+'.npz')
u=v['targets']
u[:,:,3:7]/=norm(u[:,:,3:7],axis=2)[:,:,None]
u[:,:,7:]=np.clip(u[:,:,7:],lo,hi)
np.savez_compressed(Path(os.environ['R'])/'plan.npz',targets=u[:1450],initial=v['initial'])
