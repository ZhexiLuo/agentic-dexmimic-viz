from hold import *
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import RotationSpline
def smoothstep(x):
 t=np.clip(x,0,1)
 return t*t*(3-2*t)
def path(x,tilt=.85,head=0,extra=0):
 t=np.arange(len(h))
 g=fk(x)-p[0]
 rv=(r*r[0].inv()).as_rotvec()
 lift=smoothstep((t-34)/14)*smoothstep((137-t)/10)
 rv[:,:2]*=tilt
 rv[:,2]+=np.deg2rad(10)*smoothstep((t-25)/8)*smoothstep((54-t)/18)
 rv[:,2]+=np.deg2rad(head)*lift
 rv[:35]=0
 rv[140:]=rv[140]
 u=Rot.from_rotvec(rv)
 bias=h[:,tips].mean(1)-p-u.apply(g[tips].mean(0))
 pos=p.copy()
 pos+=bias*lift[:,None]*.67
 pos[:,2]=p[:,2]+lift*(extra+.25*bias[:,2])
 pos[:35]=p[0]
 pos[140:]=p[140]
 return np.c_[pos+u.apply(g[0]),quat(u*rot(x[3:7])),np.tile(x[7:],(len(t),1))]
def sample(path,sigma=1.4):
 t=np.arange(len(path))/30
 f=np.arange(1971)/300
 a=smooth(path,sigma,axis=0)
 spl=CubicSpline(t,a,bc_type='clamped')
 R=RotationSpline(t,rot(a[:,3:7]))
 x=spl(f)
 x[:,3:7]=quat(R(f))
 u=x.copy()
 v=spl(f,1)
 acc=spl(f,2)
 u[:,:3]+=v[:,:3]*(62.42/300)+acc[:,:3]*.0114
 u[:,3:7]=quat(R(f)*Rot.from_rotvec(.203*R(f,1)+.001*R(f,2)))
 u[:,7:]+=v[:,7:]*(-m.actuator_biasprm[-22:,2]/m.actuator_gainprm[-22:,0])
 return x,u
def plan(x,strength=8,tilt=.85,head=0,extra=0):
 path0=path(x,tilt,head,extra)
 z,u=sample(path0)
 t=np.arange(len(z))/10
 w=smoothstep((t-28)/6)*smoothstep((146-t)/6)
 u[:,7:]+=w[:,None]*squeeze(x,strength)
 u[:,2]+=.005*w
 u[:,3:7]=quat(Rot.from_rotvec(w[:,None]*[.010,.004,0])*rot(u[:,3:7]))
 return z,u
def simulate(z,u,i0=26,i1=145,debug=5):
 mj.mj_resetData(m,d)
 d.qpos[14:17]=[-1,-1,1]
 d.qpos[-29:]=z[10*i0]
 trace=[]
 for tick in range(i0*10,i1*10+1):
  a=u[tick]
  v=d.qvel[-28:]
  wrist=d.qpos[-29:]
  force=d.qfrc_applied[-28:]
  force[:3]=300*(a[:3]-wrist[:3])-62.413*v[:3]
  mj.mju_subQuat(force[3:6],a[3:7],wrist[3:7])
  force[3:6]=force[3:6]*20-4.0615*v[3:6]
  d.ctrl[-22:]=a[7:]
  mj.mj_step(m,d)
  if tick%10:continue
  i=tick//10
  f=np.zeros(5)
  for k,c in enumerate(d.contact):
   b1,b2=m.geom_bodyid[c.geom]
   if b1!=1 or b2<37:continue
   ff=np.zeros(6)
   mj.mj_contactForce(m,d,k,ff)
   f[fingers.index(m.body(b2).name.split('_')[1])]+=ff[0]
  he=np.linalg.norm(d.xpos[ids]-h[i],axis=1)*1000
  oe=(d.xpos[1]-p[i])*1000
  we=(d.xpos[37]-z[tick,:3])*1000
  ang=(rot(d.xquat[1])*r[i].inv()).as_rotvec()*57.3
  trace.append(np.r_[he.mean(),he[tips].mean(),np.linalg.norm(oe),np.linalg.norm(ang)])
  if debug and i%debug==0:print(i,'h',he.mean().round(1),he[tips].mean().round(1),'o',oe.round().astype(int),'ang',ang.round().astype(int),'w',we.round().astype(int),'force',f.round(1))
 print('max',np.max(trace,0),'frames',i0+np.argmax(trace,0))
 return np.array(trace)
if __name__=='__main__':
 x=np.load('hold.npy')
 for strength in [9,14,5]:
  z,u=plan(x,strength)
  simulate(z,u,debug=5 if strength==9 else 15)
