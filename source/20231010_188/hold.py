from tune import *
def refine(p,pad,target,weight,avoid=.05,steps=4):
 for i in range(steps):
  z,err=fit_obj(p,target,table=False)
  g=Rot.from_rotvec(z[:3]*.01).inv().apply(href[target]-z[3:])
  fk(p)
  err=np.linalg.norm(local(d.xpos[ids])-g,axis=1)
  wt=np.where(np.isin(np.arange(21),T),3.9,1)/np.maximum(err/30,.6)
  p=solve(p,g,pad,gap=avoid,weight=weight,reg=.21,n=18,collision=40,pt=wt)
 return p
def adjust(p,target=65,amt=.0):
 a=p.copy()
 fk(p)
 pad=local(d.geom_xpos[pads])
 org=m.geom_pos[0].copy()
 m.geom_pos[0,2]-=.4
 d.qpos[7:10]=[0,-1,1]
 for i in range(4):
  z,err=fit_obj(a,target,table=False)
  g=Rot.from_rotvec(z[:3]*.01).inv().apply(href[target]-z[3:])
  b=solve(a,g,gap=1.,weight=0,reg=.3,n=12,collision=15,fix=25)
  a[20:]=b[20:]
  if amt:a[7:20]=p[7:20]+amt*(b[7:20]-p[7:20])
 m.geom_pos[0]=org
 d.qpos[:14]=m.qpos0[:14]
 return a
def stats(p):
 return np.array([fit_obj(p,i,table=False)[1] for i in [29,40,65,110,120]]).round(1)
def candidate(k):
 i,k2=divmod(k,5)
 p=grasp_pose(1)
 pp=np.array([[2,-21,-5],[52,4,-4],[49,-16,-5],[50,-34,-6],[52,-55,-6.]])
 pp[0,1]=[-12,-16,-19,-22,-24][k2]
 pp[1:,1]+=[0,6,-5,0,1][i]
 pp[1:,2]+=[0,0,0,6,1][i]
 if i==4:
  p=grasp_pose(0)
 pp[0,2]=-6
 p=refine(p,pp,70,[12,8,8,2,1])
 fk(p)
 pad=local(d.geom_xpos[pads])
 e=np.linalg.norm(d.xpos[ids]-ref[18],axis=1)*1000
 a=adjust(p)
 np.savez(f'opt{k}',p=p,a=a)
 sc=stats(a)
 return k, e.mean().round(),e[T].mean().round(),pad[:3].round().astype(int).tolist(),sc.max(axis=0), sc[2]
if __name__=='__main__':
 import multiprocessing as mp
 with mp.Pool(6) as pool:
  for item in pool.imap(candidate,range(25)):print(*item)
