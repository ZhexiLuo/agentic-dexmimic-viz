import os, h2r_io,numpy as np,mujoco as mj
from scipy.spatial.transform import Rotation as Rot
task=h2r_io.load_task(os.environ['T'])
demo=task.demo
np.set_printoptions(suppress=True,precision=4)
m=mj.MjModel.from_xml_path(str(task.scene_xml))
d=mj.MjData(m)
mj.mj_forward(m,d)

from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d as gf
from scipy.interpolate import CubicSpline, PchipInterpolator
def rot(q):
 return Rot.from_quat(np.roll(q,-1,axis=-1))
def quat(r):
 return np.roll(r.as_quat(),1,axis=-1)
p,q=demo.part_pose('tool')
r=rot(q)
R=r.as_matrix()
ids=np.array([m.body('right_hand_C_MC').id,m.body('right_thumb_MC').id,42,43,45,47,48,49,51,53,54,55,57,59,60,61,63,66,67,68,70])
h=demo.hands['right'].joints_m[:,[0,13,14,15,16,1,2,3,17,4,5,6,18,10,11,12,19,7,8,9,20]]
local=(h-p[:,None,:])@R
tips=np.arange(4,21,4)
lim=m.jnt_range[-22:].T
d.qpos[14:17]=[1,0,1]
def setpose(x):
 d.qpos[43:46]=p[0]+R[0]@x[:3]
 d.qpos[46:50]=quat(r[0]*Rot.from_rotvec(x[3:6]))
 d.qpos[50:]=x[6:]
 mj.mj_forward(m,d)
 return (d.xpos[ids]-p[0])@R[0]
def show(x):
 pts=setpose(x)
 print(np.round(pts*1000).astype(int).T)
 print([(c.geom.tolist(),round(1000*c.dist,2)) for c in d.contact if max(c.geom)>105])
base=Rot.from_matrix([[1,0,0],[0,0,-1],[0,1,0]])
x0=np.r_[-.137,.049,.040,base.as_rotvec(),1.2,0,.45,0,.2, [0.23,0,1.4,1.]*3,.15,.23,0,1.4,1.]

from scipy.optimize import minimize
def ik(target,x,weights=None,reg=0.004,pen=0,margin=0.,n=80,anchor=None):
 jac=np.zeros((3,m.nv))
 scale=np.r_[np.ones(3)*.07,np.ones(25)]
 if anchor is None: anchor=x
 if weights is None: weights=np.ones(21)
 def obj(y):
  u=y*scale
  d.qpos[43:46]=p[0]+R[0]@u[:3]
  d.qpos[46:50]=quat(r[0]*Rot.from_rotvec(u[3:6]))
  d.qpos[50:]=u[6:]
  mj.mj_kinematics(m,d)
  mj.mj_comPos(m,d)
  err=d.xpos[ids]-(target@R[0].T+p[0])
  loss=(err**2*np.square(weights)[:,None]).sum()
  grad=np.zeros(m.nv)
  for i,e in zip(ids,err*np.square(weights)[:,None]):
   mj.mj_jacBody(m,d,jac,None,i)
   grad+=e@jac
  if pen:
   mj.mj_camlight(m,d)
   mj.mj_fwdPosition(m,d)
   for c in d.contact:
    a,b=c.geom
    if b<106 and a<106: continue
    delta=c.dist-margin
    if delta>=0: continue
    loss+=pen**2*delta**2
    for g,sign in [(a,-1),(b,1)]:
     if g<106:continue
     mj.mj_jac(m,d,jac,None,c.pos,m.geom_bodyid[g])
     grad+=sign*pen**2*delta*(c.frame[:3]@jac)
  grad=grad[40:]
  grad[:3]=grad[:3]@R[0]
  v=u[3:6]
  J=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
  theta=np.linalg.norm(v)+1e-10
  grad[3:6]=grad[3:6]@(np.eye(3)-(1-np.cos(theta))/theta**2*J+(theta-np.sin(theta))/theta**3*(J@J))
  diff=y-anchor/scale
  return 1e5*(loss+np.sum((reg*diff)**2)),2e5*(grad*scale+reg**2*diff)
 m.geom_margin[106:]=max(0,margin)
 out=minimize(obj,x/scale,jac=True,method='L-BFGS-B',bounds=[(None,None)]*6+list(zip(*lim)),options={'maxiter':n,'maxcor':24,'ftol':1e-11})
 m.geom_margin[106:]=0.
 return out.x*scale
def makegrip():
 goal=local[40:86].mean(0)
 goal[tips]=np.array([[-45,1,109],[-48,4,60],[-69,8,46],[-72,6,26],[-70,1,6]])*.001
 goal[tips[1:]-1]=np.array([[-56,-21,68],[-68,-20,48],[-72,-20,26],[-72,-23,6]])*.001
 goal[tips[1:]-2]=np.array([[-85,-27,71],[-99,-25,49],[-100,-26,28],[-98,-25,5]])*.001
 w=np.ones(21)
 w[tips]=4
 w[tips[1:]-1]=2
 x=x0.copy()
 x[1]=.104
 x[:3]=[-.155,.07,.022]
 x[3:6]=(Rot.from_rotvec([-.25,-.35,.45])*base).as_rotvec()
 x=ik(goal,x,w,reg=.005,n=160)
 show(x)
 for pen in [3,12,35]:
  x=ik(goal,x,w,reg=.006,pen=pen,margin=.0003,n=120)
 return x
