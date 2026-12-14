from build import *
def refine(i=6,n=12,rot=[14,9,15],shift=[1,1,0],end=[2,3,0],sw=.5,op=.60,high=1,off=103):
 x=np.load(f'g{i}.npy')
 u=plan(x,n=n,shift=np.array(shift),rot=np.array(rot),sw=sw,op=op,high=high,off=off,lead=.003)
 return u
def find(args):
 i,n,seed=args
 u=refine(i,n)
 e,z,a=sim(u,seed=seed)
 print(' '.join([str([i,n,seed]),str(e[:,1:5].max(0).round(2)),str(e[:,1:5].argmax(0)),str(e[59,5:].round(1)),str(e[92,5:].round(1)),str(e[-1,5:].round(1))]))
 np.savez(f'f{i}.{n}.{seed}.npz',e=e,z=z,a=a)
if __name__=='__main__':
 with Pool(3) as pool:
  pool.map(find,[(i,n,s) for s in [-1,0,2,5] for i in [1,3,4,6,7] for n in [10,14,17]],chunksize=1)

