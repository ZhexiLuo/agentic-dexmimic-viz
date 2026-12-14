from pinch import *
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import RotationSpline
def pathq(x,sigma=1.05,blend=.6):
 a=fk(x)
 shift=(h-(a@r.as_matrix().transpose(0,2,1)+p[:,None]))[:,tips].mean(1)
 shift[:32]=0
 shift[104:]=0
 pos=p+r.apply(x[:3])+blend*shift
 pos[:32]=p[0]+r[0].apply(x[:3])
 pos[32:]+=np.clip((np.arange(32,109)-32)[:,None]/4,0,1)*[0,0,.006]
 ori=(r*Rot.from_rotvec(x[3:6])).as_quat(scalar_first=True)
 ori[:32]=ori[0]
 ori*=np.cumprod(np.r_[1,np.sign(np.sum(ori[1:]*ori[:-1],axis=1))])[:,None]
 path=smooth(np.c_[pos,ori],sigma,axis=0,mode='nearest')
 q=CubicSpline(np.arange(109)*10,path)(np.arange(1081))
 q[:,3:7]/=np.linalg.norm(q[:,3:7],axis=1,keepdims=True)
 return np.c_[q,np.tile(x[6:],(1081,1))]
def motion(q):
 R=Rot.from_quat(q[:,3:7],scalar_first=True)
 v=np.diff(q[:,:3],axis=0)*300
 w=(R[:-1].inv()*R[1:]).as_rotvec()*300
 vel=np.r_[np.zeros((1,6)),np.c_[v,w]]
 return vel,np.gradient(vel,axis=0)*300
def sim(q,u,start=200,stop=1080,verbose=True,lag=0,seed=0):
 vel,acc=motion(q)
 rng=np.random.default_rng(seed)
 mj.mj_resetData(m,d)
 d.qpos[-29:]=q[start]
 d.qpos[14:17]=[-1,0,1]
 mj.mj_forward(m,d)
 gains=np.array([300,62.4,20,4.07])
 states=[]
 errors=[]
 prev=np.zeros(6)
 for i in range(start,stop+1):
  Q=d.qpos[-29:]
  V=d.qvel[-28:-22]
  if i%10==0:
   j=i//10
   mj.mj_kinematics(m,d)
   E=np.linalg.norm(d.xpos[ids]-h[j],axis=1)*1000
   dp=(d.qpos[:3]-p[j])*1000
   dr=(Rot.from_quat(d.qpos[3:7],scalar_first=True)*r[j].inv()).as_rotvec(degrees=True)
   errors.append([np.linalg.norm(dp),np.linalg.norm(dr),E.mean(),E[tips].mean()])
   if verbose and j%4==0:
    print(j,'pos',dp.round().astype(int),'rot',dr.round().astype(int),'hand',np.round(errors[-1][2:],1),'contacts',sorted(set(max(c.geom) for c in d.contact if min(c.geom) in tool and max(c.geom)>106)))
  states.append((Q.copy(),V.copy()))
  k=max(i-lag,start)
  a,b=states[k-start]
  err=np.r_[q[k,:3]-a[:3],(Rot.from_quat(a[3:7],scalar_first=True).inv()*Rot.from_quat(q[k,3:7],scalar_first=True)).as_rotvec()]
  dv=vel[k]-b
  fb=err*[2850]*1
  fb[3:]=err[3:]*510
  fb+=dv*[81,81,81,31,31,31]
  f=(acc[i]+fb)*[3.25,3.25,3.25,.21,.21,.21]
  f[3:]=np.clip(f[3:]+4.07*V[3:],-38,38)-4.07*V[3:]
  d.qfrc_applied[-28:-22]=f
  d.ctrl[-22:]=u[i]
  mj.mj_step(m,d)
 return np.array(errors),np.array([a for a,b in states])
def trial(x,target,start=200,**kw):
 q=pathq(x)
 u=x[6:]+np.clip((np.arange(len(q))-start)[:,None]/55,0,1)*(target-x[6:])
 return sim(q,u,start=start,**kw)
if __name__=='__main__':
 obj=np.load('grasp.npz')
 trial(obj['x'],obj['u'])
