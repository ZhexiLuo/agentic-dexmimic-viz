from grip import *
gr=np.load('grasp.npy')
ticks=np.arange(1351)
t=ticks/10
def wave(x,y):
 return PchipInterpolator(x,y,axis=0)(np.clip(t,x[0],x[-1]))
def smooth(x,s=12):
 return gf(x,s,axis=0,mode='nearest')
def expand(arr):
 return CubicSpline(np.arange(136),arr,axis=0)(t)
def vel(x):
 return np.gradient(x,axis=0)*300
def omega(rr):
 return (rr[1:]*rr[:-1].inv()).as_rotvec()*300
def twist(rr):
 w=omega(rr)
 return np.vstack([w[0],.5*(w[1:]+w[:-1]),w[-1]])
def world(x,pp,rr):
 return np.c_[pp+rr.apply(x[:,:3]),quat(rr*Rot.from_rotvec(x[:,3:6])),x[:,6:]]
def objpath():
 pp=smooth(expand(p),14)
 rr=rot(smooth(expand(q),14))
 return pp,rr
def inv(y,load,pp):
 pos=y[:,:3]
 rr=rot(y[:,3:7])
 v=vel(pos)
 a=vel(v)
 w=twist(rr)
 alpha=vel(w)
 mg=(vel(vel(pp))+[0,0,9.81])*.5*load[:,None]
 force=3.25*a+62.41*v+mg
 torque=.207*alpha+4.062*w+np.cross(pp-pos,mg)+np.cross(rr.apply([.01,0,.028]),3.25*a)
 u=y.copy()
 u[:,:3]+=force/300
 u[:,3:7]=quat(Rot.from_rotvec(torque/20)*rr)
 return u
def simulate(u,i0=0,i1=1351,initial=None,detail=(),lag=0,model=m,seed=-1):
 m1=model
 dat=mj.MjData(m1)
 dat.qpos[14:17]=[1,0,1]
 dat.qpos[43:]=u[i0] if initial is None else initial
 mj.mj_forward(m1,dat)
 err=np.empty(3)
 path=np.zeros((1351,72))
 kp=np.zeros((1351,21,3))
 contacts=[]
 gains=np.array([300,62.41336,20,4.06153])
 idx=np.arange(len(u))-lag
 if seed>=0:
  rng=np.random.default_rng(seed)
  k=rng.uniform(.95,1.05,2)
  gains[::2]*=k
  gains[1::2]*=np.sqrt(k)*rng.uniform(.95,1.05,2)
  idx=np.maximum.accumulate(np.arange(len(u))-rng.integers(0,2,len(u))*5)
 for i in range(i0,i1):
  path[i]=dat.qpos
  kp[i]=dat.xpos[ids]
  a=u[max(i0,idx[i])]
  mj.mju_subQuat(err,a[3:7],dat.qpos[46:50])
  dat.qfrc_applied[40:43]=gains[0]*(a[:3]-dat.qpos[43:46])-gains[1]*dat.qvel[40:43]
  dat.qfrc_applied[43:46]=gains[2]*err-gains[3]*dat.qvel[43:46]
  dat.ctrl[22:]=a[7:]
  mj.mj_step(m1,dat)
  if i in detail:
   f=np.zeros(6)
   cc=[]
   for j,c in enumerate(dat.contact):
    if min(c.geom)<27 and max(c.geom)>=106:
     mj.mj_contactForce(m1,dat,j,f)
     cc.append((c.geom.tolist(),round(f[0].item(),1)))
   print(i,cc)
 return path,kp
def diag(path,kp,start=0,end=135,step=5):
 ii=np.arange(start,end+1,step)
 sel=path[ii*10]
 dp=(sel[:,:3]-p[ii])*1000
 dr=(r[ii].inv()*rot(sel[:,3:7])).as_rotvec()*57.3
 diff=np.linalg.norm(kp[ii*10]-h[ii],axis=2)*1000
 print('fr   obj dx dy dz   rot xyz   wrist dx dy dz   kp tip')
 print(np.round(np.c_[ii,dp,dr,(sel[:,43:46]-h[ii,0])*1000,diff.mean(1),diff[:,tips].mean(1)]).astype(int))
def griptest(delta,x=gr,detail=(),end=101,step=5):
 xx=np.tile(x,(1351,1))
 pp,rr=objpath()
 pose=world(xx,pp,rr)
 u=inv(pose,wave([31,40,99,107],[0,1,1,0]),pp)
 u[:,7:]+=wave([24,30],[0,1])[:,None]*delta
 path,kp=simulate(u,230,end*10+1,pose[230],detail=detail)
 diag(path,kp,25,end,step)
 return path,kp
delta=np.r_[.15,-.15,.16,-.16,.2,[.18,0,.2,.35]*3,.05,.2,0,.2,.45]
