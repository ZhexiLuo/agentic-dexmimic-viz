import os,numpy as np,h2r_io,mujoco as mj
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import least_squares
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
task=h2r_io.load_task(os.environ['T'])
m=mj.MjModel.from_xml_path(str(task.scene_xml))
d=mj.MjData(m)
d.qpos[43:46]=[.9,0,1]
d.qpos[14:17]=[0,0,0]
mj.mj_forward(m,d)
p,q=task.demo.part_pose('target')
hand=task.demo.hands['left'].joints_m
np.set_printoptions(suppress=True,precision=4,linewidth=170)

ids=np.array([4,6,8,9,11,13,14,15,17,19,20,21,23,25,26,27,29,30,33,34,36])
ids[17]=32
h=hand[:,[0,13,14,15,16,1,2,3,17,4,5,6,18,10,11,12,19,7,8,9,20]]
tips=np.array([4,8,12,16,20])
grip=np.mean(h[40:91]-p[40:91,None,:],axis=0)
L,U=m.actuator_ctrlrange[:22].T
def setpose(x):
 d.qpos[14:17]=x[:3]
 d.qpos[17:21]=Rot.from_rotvec(x[3:6]).as_quat(scalar_first=True)
 d.qpos[21:43]=x[6:]
 mj.mj_kinematics(m,d)
 return d.xpos[ids]

def start(g):
 ids0=[1,5,9,13,17]
 rv=Rot.align_vectors(g[ids0]-g[0],setpose(np.zeros(28))[ids0])[0].as_rotvec()
 return np.r_[g[0],rv,[.85,.08,.5,.14,.54],np.tile([.12,0,.65,.35],3),.1,[.12,0,.65,.35]]

def fit(g,init=None,wtips=3.5,table=.761,reg=0.002,maxit=60):
 if init is None:init=start(g)
 wt=np.ones(21)
 wt[tips]=wtips
 def res(x):
  a=setpose(x)
  return np.r_[((a-g)*wt[:,None]).ravel(),reg*(x[3:]-init[3:]),np.minimum(0,a[:,2]-table)*5]
 return least_squares(res,init,bounds=(np.r_[np.full(6,-np.inf),L],np.r_[np.full(6,np.inf),U]),max_nfev=maxit).x
def contacts(x):
 setpose(x)
 mj.mj_fwdPosition(m,d)
 for c in d.contact:
  if max(c.geom)<52:continue
  print(c.geom[0],m.geom(c.geom[0]).name,c.geom[1],m.geom(c.geom[1]).name,(c.pos-p[0])*1e3,round(c.dist*1000,2))
def show(x,g):
 a=setpose(x)
 print(x)
 print(np.round((a-p[0])*1e3).astype(int).T)
 print(np.round((g-p[0])*1e3).astype(int).T)
 print(np.linalg.norm(a-g,axis=-1)*1000)
 contacts(x)

