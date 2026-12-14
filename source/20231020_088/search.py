from force import *
import time,sys
from multiprocessing import Pool
def metric(e):
 s=e/[37,24,33,24]
 return s.max()*.4+s.max(0)@[.2,.4,.1,.35]+s.mean(0)@[.2,.45,.12,.32]
def simulate(z):
 x,u,g=z
 m.geom_friction[gm,0]=g
 m.geom_friction[3:27,0]=min(g,1)
 e,S=trial(x,u,start=255,stop=1010,verbose=False)
 e=e[4:]
 return metric(e),e.max(0)
def variant(par):
 a,b,c,d0,e,f,g=par
 x=np.load('deep.npz')['x']
 target=ref.copy()
 target[4]=np.array([52+a,-47+b,c])*.001
 target[3]=target[4]+[.005,-.007,.026]
 target[2]=[.058,-.073,.059]
 target[tips[1:]]=np.array([[86,-18,-16],[73,-36,-24],[49,-54,-30],[29,-77,-21]])*.001
 target[tips[1:],2]+=d0*.001
 target[[5,9,13,17],:2]*=e
 target[0,2]+=f*.001
 try:z=solve(x,target,wt=1.85,margin=.00015,nfev=28)
 except ValueError:return
 u=grasp_force(z,g,grav=1.4,fric=.55)
 return z,u
def search(n,filename,rand=33):
 rng=np.random.default_rng(rand)
 now=time.time()
 best=1e3
 with Pool(4) as pool:
  for i in range(n):
   if i==0:
    pars=rng.uniform([-9,-12,-25,-8,.7,-28,12],[9,10,7,14,1.05,22,29],(24,7))
    samples=[x for x in pool.map(variant,pars) if x is not None]
    z=np.load("deep.npz")['x']
    samples.append((z,grasp_force(z,20,grav=1.8,fric=.65)))
    old=[]
   else:
    samples=[]
    for j in range(20):
     _,x,u,_=old[rng.integers(0,min(len(old),6))]
     scale=np.array([.045,.032,.07,.03,.12]+[.045,.028,.12,.16]*3+[.04,.045,.028,.12,.16])
     v=(u-x[6:])*rng.uniform(.84,1.22)+rng.normal(size=22)*scale*rng.uniform(.2,1.)
     samples.append((x,np.clip(x[6:]+v,lo,hi)))
   res=pool.map(simulate,[(x,u,1.) for x,u in samples])
   ranked=sorted([(s,x,u,e) for (s,e),(x,u) in zip(res,samples)]+old,key=lambda y:y[0])
   old=ranked[:7]
   print(round(time.time()-now,1),i,'best',[(round(s,3),e.round(1)) for s,x,u,e in old[:3]],flush=True)
   s,x,u,e=old[0]
   if best>s:
    best=s
    np.savez(filename,x=x,u=u)
   if i%4==0:np.savez(filename+'-pop',x=[a[1] for a in old],u=[a[2] for a in old])
if __name__=='__main__':
 search(int(sys.argv[1]),sys.argv[2])
