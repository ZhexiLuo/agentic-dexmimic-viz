from phase import *
import correct
from scipy.spatial import ConvexHull
def hull():
 g=m.mesh('tool_visual')
 v=m.mesh_vert[g.vertadr[0]:g.vertadr[0]+g.vertnum[0]]
 d.qpos[:14]=m.qpos0[:14]
 mj.mj_fwdPosition(m,d)
 v=local(v@d.geom_xmat[2].reshape(3,3).T+d.geom_xpos[2])
 return v[ConvexHull(v).vertices][::2]
HULL=hull()
def optimize_land(hand,tool,i,z0):
 goal=(ref[i]-x[i])*1e3
 points=loc[i].inv().apply(pts)
 rel=tool[1]*r[i].inv()
 off=(tool[0]-x[i])*1000
 obj=rel.apply(points)+off
 verts=rel.apply(loc[i].inv().apply(HULL))+off
 floor=(.75-x[i,2])*1000
 def fun(z,info=False):
  R=Rot.from_rotvec(z[3:]/100)
  A=R.as_matrix().T
  err=np.linalg.norm(hand@A+z[:3]-goal,axis=-1)
  surf=np.linalg.norm(obj@A+z[:3]-points,axis=-1).mean()
  val=np.array([err.mean(),err[T].mean(),surf,(R*rel).magnitude()*57.3])
  gap=np.min(verts@A[:,2])+z[2]-floor
  hgap=(hand@A[:,2]+z[2]-floor-np.tile([11.,10.,8.,5.],5).tolist() if False else (hand@A[:,2]+z[2]-floor-np.r_[16,np.tile([11.,10.,8.,5.],5)]))
  if info:return np.r_[val,gap,hgap.min()]
  cost=np.sum((val/[38,28,47,27])**12)
  return cost+.00025*np.sum((z-z0)**2)+.06*min(gap-2,0)**2+.03*min(hgap.min(),0)**2
 z=minimize(fun,z0,method='BFGS',options=dict(maxiter=55)).x
 return z,fun(z,True)
def make(k='e4',source='sim4.npy',lock=126):
 S=np.load(source)[::10]
 dat=np.load('input'+k+'.npz')
 ps,u=dat['ps'],dat['u']
 Y=markers(S[None])[0]
 s=S[lock]
 L=rot(s[-29:]).inv()
 offset=L.apply(s[:3]-s[-29:-26])
 rel=L*rot(s)
 z=np.zeros((161,6))
 for i in range(121,142):
  h=(Y[i]-x[i])*1000
  wr=rot(S[i,-29:])
  tool=S[i,-29:-26]+wr.apply(offset),wr*rel
  z[i],err=optimize_land(h,tool,i,z[i-1])
  print(i,err.round(1),z[i].round().astype(int))
 z*= (smoothstep((np.arange(161)-121)/4)*smoothstep((143-np.arange(161))/4))[:,None]
 z=smooth(z,.9,axis=0)
 return apply_mod(ps,u,z)
if __name__=='__main__':
 ps,u=make()
 s=sim(ps[0],u)
 errs=diagnose(s,verbose=False)
 for i in range(123,146):
  print(i,errs[i].round(1),local(s[10*i,:3]).round().astype(int))
 np.savez('land',ps=ps,u=u,s=s)
