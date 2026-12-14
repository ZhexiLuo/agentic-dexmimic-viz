from check import *
def make(op=.55,n=12,rot=(11,5,15),inc=0,adj=0):
 z=lift(i=1,n=n,rot=rot,free=.8,op=op)
 t=np.arange(1351)/10
 f=PchipInterpolator([0,22,25,28,30,32,135],[0,0,1,1,.45,0,0])(t)
 z[:,15]-=f*inc
 z[:,1]-=f*adj
 v=PchipInterpolator([0,34,38,42,48,88,95,102,107,111,135],np.array([[0,0,0],[0,0,0],[-3,-1,2],[-3,0,4],[-3,0,4],[-3,0,6],[-2,0,7],[-3,0,4],[-3,0,3],[0,0,0],[0,0,0]])/1e3)(t)
 z[:,:3]+=v
 return ff(z,.003,6)
def trial(params):
 num,op,inc,adj=params
 u=make(op=op,inc=inc,adj=adj)
 np.savez(f'test{num}.npz',u=u)
 a=np.array([sim(u,seed=s)[0][:,1:5].max(0) for s in [35,58,0,2,5,1,44]])
 print(num,op,inc,adj,a.max(0).round(1).tolist(),a[0].round(1).tolist(),np.percentile(a,70,axis=0).round(1).tolist())
if __name__=='__main__':
 with Pool(3) as pool:
  pool.map(trial,[(i,p,k,d) for i,(p,k,d) in enumerate((p,k,d) for p in [.48,.68] for k in [0,.045,.09] for d in [0,.005])],chunksize=1)
