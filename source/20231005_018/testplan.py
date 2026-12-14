import numpy as np
from pathlib import Path
import sys
left=np.load("leftdev/left.npz")
q=left['q']
v=np.repeat(q,10,axis=0)
v[:-10]+=np.tile(np.arange(10)/10.,128)[:,None]*np.repeat(q[1:]-q[:-1],10,axis=0)
v[:,3:7]/=np.linalg.norm(v[:,3:7],axis=1,keepdims=True)
initial=np.load("plan.npz")["initial"][29:]
u=np.load(sys.argv[1])
np.savez("plan.npz",initial=np.r_[left["initial"],initial],q=np.c_[v[:1280],u[:1280]])
