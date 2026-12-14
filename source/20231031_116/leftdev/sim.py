from pinch import *
from time import perf_counter
def randomize(m,seed):
 rng=np.random.default_rng(max(seed,0))
 u=rng.uniform
 gains=np.array([300.,62.43259,20.,4.0714])
 offset=np.zeros(22)
 delays=np.zeros(1351,dtype=int)
 if seed>=0:
  s=u(.949,1.049,2)
  gains[::2]*=s
  gains[1::2]*=np.sqrt(s)*u(.95,1.05,2)
  s=u(.949,1.049,22)
  m.actuator_gainprm[:22,0]*=s
  m.actuator_biasprm[:22,1]*=s
  m.actuator_biasprm[:22,2]*=np.sqrt(s)*u(.95,1.05,22)
  m.dof_frictionloss[18:40]*=np.exp(u(-.3466,.3466,22))
  m.dof_damping[18:40]*=np.exp(u(-.3466,.3466,22))
  m.dof_armature[18:40]*=u(.9,1.1,22)
  m.body_ipos[2]+=u(-1,1,3)*[.006,.0045,.0026]
  h,o=u(.75,1.25,2)
  t,t2=np.exp(u(-.3466,.3466,2))
  m.geom_friction[52:106,:2]*=[h,t]
  m.geom_friction[27:52,:2]*=[min(h,o),min(t,t2)]
  m.geom_friction[0,:2]*=[o,t2]
  s=u(.9,1.1)
  m.body_mass[2]*=s
  m.body_inertia[2]*=s*u(.85,1.15)
  offset=u(-.005,.005,22)
  lag=rng.integers(0,2,1351)*5
  t=np.arange(len(lag))
  delays=t-np.maximum.accumulate(t-lag)
 return gains,offset,delays

def sim(u,seed=-1,verbose=(),mode='all',start=0,stop=1350):
 import copy
 model=copy.copy(m)
 data=mj.MjData(model)
 (kt,dt,kr,dr),bias,delays=randomize(model,seed)
 mj.mj_setConst(model,data)
 data.qpos[43:46]=[.9,0,1]
 data.qpos[:14]=np.r_[*task.initial_object_state['object_roots'].values()]
 data.qpos[14:43]=u[start]
 r=np.empty(3)
 arr=[]
 rng=np.random.default_rng(max(seed,0)+111)
 push=np.zeros((136,6))
 if seed>=0:
  push=rng.normal(size=(136,6))*[.013,.013,.013,.00003,.00003,.00006]
  i=rng.integers(43,93)
  a,b=rng.normal(size=(2,3))
  push[i,:3]+=a/np.linalg.norm(a)*np.minimum(np.abs(rng.normal()),2)*2.4525*.13
  push[i,3:]+=b/np.linalg.norm(b)*np.minimum(np.abs(rng.normal()),2)*7.5*.00015
 for k in range(start,stop+1):
  data.xfrc_applied[2]=push[k//10]
  tar=u[max(start,k-delays[k])]
  data.qfrc_applied[12:15]=kt*(tar[:3]-data.qpos[14:17])-dt*data.qvel[12:15]
  mj.mju_subQuat(r,tar[3:7],data.qpos[17:21])
  data.qfrc_applied[15:18]=kr*r-dr*data.qvel[15:18]
  data.ctrl[:22]=tar[7:]-bias
  if k%10==0:
   mj.mj_kinematics(model,data)
   arr.append((data.qpos[:43].copy(),data.xpos[ids].copy()))
  mj.mj_step(model,data)
  if k in verbose:
   cs={}
   for i,c in enumerate(data.contact):
    if max(c.geom)<52 or min(c.geom)>=52:continue
    a=np.empty(6)
    mj.mj_contactForce(model,data,i,a)
    j=max(c.geom)
    cs[j]=cs.get(j,0)+a[0]
   print(k,[(int(j),round(float(v),1)) for j,v in cs.items()],(data.qpos[7:10]-p[k//10])*1000)
 z,hands=map(np.array,zip(*arr))
 ss=slice(start//10,stop//10+1)
 e=np.linalg.norm(hands-h[ss],axis=-1)*1000
 R=(Rot.from_quat(z[:,10:14],scalar_first=True)*Rot.from_quat(q[ss],scalar_first=True).inv()).as_rotvec()*57.29578
 return np.c_[np.arange(start,stop+1,10)/10,e.mean(1),e[:,tips].mean(1),np.linalg.norm(z[:,7:10]-p[ss],axis=1)*1000,np.linalg.norm(R,axis=1),R,(z[:,7:10]-p[ss])*1000],z,hands

def preload(x,F=12.):
 setup(x)
 jx=np.zeros(28)
 for j,f in zip([63,73,83],[-F,F*.5,F*.5]):
  ds,gi,v=min((dist(j,i)[0],i,dist(j,i)[1]) for i in [28,29])
  J=jpos(v[:3],m.geom_bodyid[j])
  jx+=J[0]*f
 return jx[6:]/m.actuator_gainprm[:22,0]

def segment(x,delta,t=np.arange(1351)/10,off=-.03,ang=0,gain=1.):
 k=[0,22,30,34,35,37,100,103,108,115,135]
 dy=PchipInterpolator(k,[off,off,0,0,0,0,0,0,0,off,off])(t)
 f=PchipInterpolator(k,[-.5,-.5,-.5,.5,.85,1,1,0,-.5,-.5,-.5])(t)
 w=PchipInterpolator([0,36,40,95,102,135],[0,0,1,1,0,0])(t)
 step=gaussian_filter1d(np.interp(t,np.arange(136),p[:,2]),17)
 pos=gaussian_filter1d(CubicSpline(np.arange(136),p)(t),18,axis=0)
 pos[:360]=p[0]
 pos[980:]=p[100]
 pos=gaussian_filter1d(pos,12,axis=0)
 pos+=x[:3]-p[0]
 pos[:,1]+=dy
 pos[:,2]+=w*.005
 rv=Rot.from_rotvec(np.c_[w*ang,np.zeros((len(t),2))])*Rot.from_rotvec(x[3:6])
 return np.c_[pos,rv.as_rotvec(),x[6:]+np.maximum(f[:,None],0)*delta*gain+np.minimum(f[:,None],0)*delta]

def deriv(x,k=300):
 return np.gradient(x,axis=0)*k

def ff(x,lead=0.,sigma=3):
 x=gaussian_filter1d(x,sigma,axis=0)
 R=Rot.from_rotvec(x[:,3:6])
 v=deriv(x[:,:3])
 w=(R[:-1].inv()*R[1:]).as_rotvec()*300
 w=np.vstack([w,w[-1]])
 pos=x[:,:3]+(.2081+lead)*v+.01082*deriv(v)
 rv=R*Rot.from_rotvec((.20357+lead)*w+.01005*deriv(w))
 q=x[:,6:]
 dq=deriv(q)
 q=q+(.044+lead)*dq+.0006*deriv(dq)
 u=np.c_[pos,rv.as_quat(scalar_first=True),np.clip(q,L,U)]
 u[0]=np.r_[x[0,:3],R[0].as_quat(scalar_first=True),x[0,6:]]
 return u
if __name__=='__main__':
 x=np.load('pinch.npy')
 tau=preload(x)
 print(x[6:],tau,x[6:]+tau)
 u=ff(segment(x,tau))
 t=perf_counter()
 e,z,a=sim(u,start=220,verbose=range(280,541,15))
 print(perf_counter()-t)
 print(e[::4].round(1))

