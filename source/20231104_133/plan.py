from ik import *

def interp(knots):
 return np.interp(np.arange(146),*np.array(knots).T)
yaw=gf(ori[:,2],1.35)
pitch=gf(ori[:,1],1.8)
wp=gf(p,1.35,axis=0)
wp[:41]=[78.2,57.3,759]
wp[41:46]=np.linspace(wp[40],wp[45],5)
wp[122:]=[73,46,759]
wp[:,2]+=interp([(40,0),(45,2),(56,4),(60,2),(68,0),(77,6),(83,6),(90,3),(99,6),(105,0),(113,-7),(119,-8),(123,0)])
pitch[:41]=.35
pitch[119:]=.35
yaw[:41]=152.2
yaw[122:]=150
wp[:,2]=np.maximum(wp[:,2],759+np.abs(pitch-.35)*2.5)
wp=gf(wp,1,axis=0)
rot=Rot.from_euler('ZY',np.c_[gf(yaw,1),gf(pitch,1)],degrees=True).as_matrix()
gap=interp([(25,18),(30,11),(34,7),(38,0),(118,0),(124,9),(130,17)])
lift=interp([(25,16),(31,6),(35,0),(119,0),(124,5),(132,15)])
def contacts(h,i):
 z=lift[i]
 g=gap[i]
 w=np.interp(i,[23,29,35,118,124,131],[0,6,16,16,5,0])
 if h==0:
  return {0:([-134,-21-g,-2+z],w),1:([-121,22.4+g,-2+z],w)}
 return {0:([150,22.4+g,-1+z],w),3:([141,-21-g,-2+z],w)}
def objective(h,i):
 ref=(hands[h,i]-wp[i])@rot[i]
 z=(wp[i,2]+rot[i,2,0]*(2*h-1)*140)
 floor=max(-70,751-z)
 if i<=24 or i>=130:floor=764-wp[i,2]
 elif i<32 or i>=124:floor=max(floor,759-z)
 return ref,floor,contacts(h,i) if 24<=i<131 else {}
def build(h):
 U=np.empty((146,29))
 j,floor,c=objective(h,52)
 u=solve(h,j,n=20)
 for w in [.2,.5,1]:
  u=solve(h,j,u,n=16,contact={f:(g,w*v) for f,(g,v) in c.items()},avoid=True,floor=floor,prev=u)
 U[52]=u
 for tt in [range(51,-1,-1),range(53,146)]:
  u=U[52]
  for i in tt:
   j,floor,c=objective(h,i)
   u=solve(h,j,u,n=8,prev=u,contact=c,avoid=True,floor=floor,reg=2.4)
   U[i]=u
 for i in range(1,146):
  if U[i,3:7]@U[i-1,3:7]<0:U[i,3:7]*=-1
 U=gf(U,1.6,axis=0)
 for i,u in enumerate(U):
  j,floor,c=objective(h,i)
  u[3:7]/=norm(u[3:7])
  u=solve(h,j,u,n=5,prev=u,contact=c,avoid=True,floor=floor,reg=4)
  if u[3:7]@U[i,3:7]<0:u[3:7]*=-1
  U[i]=u
  pos=fk(h,u)
  mj.mj_fwdPosition(m,a)
  e=norm(pos-j,axis=1)
  if i%4==0 or e[tips].mean()>23 or e.mean()>31:
   print(h,i,'err',np.round([e.mean(),e[tips].mean()],1),'wrist',pos[0].round().astype(int),'tips',pos[tips].round().astype(int).ravel(),'low',round(min(points(g)[:,2].min() for g in geoms[h])-floor,1))
 return U

if __name__=='__main__':
 from multiprocessing import Pool
 with Pool(2) as pool:np.save("keys",np.array(pool.map(build,[0,1])))
