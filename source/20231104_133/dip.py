from stages import *
def dip(ctrl,x,y,z,frame=62,width=2):
 t=tt
 profile=np.exp(-.5*((t-frame)/width)**2)
 p=profile+.208*np.gradient(profile)*30+.0109*np.gradient(np.gradient(profile))*900
 q=ctrl.copy()
 q[:,:,:3]+=p[:,None,None]*.001*np.array([x,y,z])
 return q.astype('f').astype('d')
def prepare(source,name):
 plan=np.load(source+'.npz')
 start,base=plan['initial'],plan['targets']
 cut=42
 states=list(pool.map(lambda e:cache(e,base,start,cut),envs))
 cs=[dip(base,*args,width=3.2) for args in [(12,15,-9),(10,14,-11),(12,10,-10),(14,13,-9),(12,14,-5),(10,12,-7),(13,10,-6),(10,15,-8),(8,13,-10),(10,10,-9)]]
 results=batch(cs,states,cut,102)
 scores=[]
 for i,out in enumerate(results):
  M,T=assess(out,cut)
  print(i,M.max((0,1)).round(2),M[:,62-cut].max(0).round(2))
  if i==0:
   for j in range(59,66):
    e=out[:,j-cut,14:].reshape(5,2,21,3)*1000-hands[:,j]
    print(j,e.mean((0,2)).round(2).ravel(),e[:,:,tips].mean((0,2)).round(1).ravel())
  scores.append((M/[37,37,27,27,43,26,36,24]).max())
 best=np.argmin(scores)
 print('best',best)
 np.savez(name,targets=cs[best],initial=start)
if __name__=='__main__':prepare('s1','dip')
