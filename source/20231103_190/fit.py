import os, numpy as np,h2r_io,mujoco as mj
from scipy.spatial.transform import Rotation as Rot
task=h2r_io.load_task(os.environ['T'])
demo=task.demo
np.set_printoptions(suppress=True,precision=4)
model=mj.MjModel.from_xml_path(str(task.scene_xml))

from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.interpolate import CubicSpline
m=model
d=mj.MjData(m)
ids=np.array([4,6,8,9,11,13,14,15,17,19,20,21,23,25,26,27,29,32,33,34,36])
tips=np.arange(4,21,4)
ref=np.array([h.joints_m[:,[0,13,14,15,16,1,2,3,17,4,5,6,18,10,11,12,19,7,8,9,20]] for h in demo.hands.values()])*1000
p,q=demo.part_pose('tool')
p=p*1000
r=Rot.from_quat(q,scalar_first=True)
gr=(ref[1]-p[:,None])@r.as_matrix()
def quat(a):return a.as_quat(scalar_first=True)
def rot(x):return Rot.from_rotvec(x[...,3:6])
def fk(x,h=1):
 a=14+h*29
 d.qpos[a:a+29]=np.r_[x[:3]*.001,quat(rot(x)),x[6:]]
 mj.mj_kinematics(m,d)
 mj.mj_comPos(m,d)
 return d.xpos[ids+h*34]*1000
def start(t,h):
 y=(t[5]-t[17])*(h*2-1)
 z=t[9]-t[0]
 x=np.cross(y,z)
 u=np.stack([x,np.cross(z,x),z],1)
 return np.r_[t[0],Rot.from_matrix(u/np.linalg.norm(u,axis=0)).as_rotvec(),[1,0,.4,0,.4],[.5,0,.6,.3]*3,0.1,.5,0,.6,.3]
def localjac(a):
 u=np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]])
 b=np.linalg.norm(a)+1e-15
 return np.eye(3)-(1-np.cos(b))/b**2*u+(b-np.sin(b))/b**3*u@u
def contacts(h):
 mj.mj_fwdPosition(m,d)
 return [c for c in d.contact if np.any((m.geom_bodyid[c.geom]>=3+h*34)&(m.geom_bodyid[c.geom]<37+h*34))]
def report(x,h=1):
 a=fk(x,h)
 print(x,a.round().astype(int).T)
 print([(m.geom(c.geom1).name,m.geom(c.geom2).name,round(c.dist*1000,2)) for c in contacts(h)])
def solve(t,h=1,x=None,w=None,pen=0,n=25,reg=3):
 if x is None:x=start(t,h)
 if w is None:
  w=np.ones(21)
  w[tips]=2
 b=12+h*28
 jids=ids+h*34
 limits=m.jnt_range[3+h*23:25+h*23]
 lo,hi=np.vstack([np.tile([-np.inf,np.inf],(6,1)),limits]).T
 weights=np.broadcast_to(np.asarray(w).reshape(21,-1),(21,3)).ravel()
 regw=reg*np.r_[[.02]*3,[1]*3,np.ones(22)]
 def err(z):
  nonlocal J
  pts=fk(z,h)
  J=np.zeros((91+128,28))
  buf=np.empty((3,m.nv))
  for i,body in enumerate(jids):
   mj.mj_jacBody(m,d,buf,None,body)
   J[3*i:3*i+3]=buf[:,b:b+28]
  J[:63]*=weights[:,None]
  f=np.r_[(pts-t).ravel()*weights,np.zeros(128),regw*(z-x)]
  if pen:
   for i,c in enumerate(contacts(h),63):
    a1,a2=m.geom_bodyid[c.geom]
    row=np.zeros(28)
    for body,sign in ((a1,-1),(a2,1)):
     mj.mj_jac(m,d,buf,None,c.pos,body)
     row+=sign*c.frame[:3]@buf[:,b:b+28]
    f[i]+=pen*c.dist*1000
    J[i]+=pen*row
  J[:-28,3:]*=1000
  J[:-28,3:6]=J[:-28,3:6]@localjac(z[3:6])
  J[-28:]=np.diag(regw)
  return f
 J=None
 return least_squares(err,x,jac=lambda z:J,bounds=(lo,hi),max_nfev=n,ftol=1e-5).x
def setup():
 d.qpos[:7]=[0,0,.4,1,0,0,0]
 d.qpos[7:10]=[1,0,0]
 d.qpos[14:17]=[1,1,0]
def grip():
 setup()
 t=gr[33:78].mean(0)
 t[tips]=[[-2,-14,10],[20,12,8],[47,19,8],[66,20,11],[83,30,15]]
 w=np.ones(21)
 w[tips]=[12,12,5,4,4]
 x=solve(t,w=w,n=70)
 report(x)
 x=solve(t,x=x,w=w,pen=10,n=80)
 report(x)
 return x
if __name__=='__main__':
 x=grip()
 d.qpos[:]=m.qpos0
 for h in [0,1]:
  for i in [0,20,25,32,55,90,104]:
   t=ref[h,i]
   x=solve(t,h)
   a=fk(x,h)
   dist=np.linalg.norm(a-t,axis=1)
   print(h,i,dist.mean(),dist[tips].mean(),len(contacts(h)))
   if i==32:report(x,h)
