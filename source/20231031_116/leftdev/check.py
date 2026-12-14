from lift import *
from pathlib import Path
import sys
def check(data):
 seed,u=data
 e,b,a=sim(u,seed=seed)
 worst=e[:,1:5].max(0)
 where=e[:,1:5].argmax(0)
 print(seed,' '.join(f'{c:.2f}' for c in worst),where.tolist(),flush=True)
 return e
if __name__=='__main__':
 name=sys.argv[1]
 num=int(sys.argv[2])
 u=np.load(name+'.npz')['u']
 with Pool(3) as pool:
  e=np.stack(pool.map(check,[(s,u) for s in range(num)],chunksize=1))
 np.save(name+'.npy',e)
 print('p50,90,95,100')
 print(np.percentile(e[:,:,1:5].max(1),[50,90,95,100],axis=0))

