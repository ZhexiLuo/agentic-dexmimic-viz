import numpy as np,h2r_io,mujoco as mj,os
from scipy.spatial.transform import Rotation as R
from scipy.optimize import minimize,least_squares
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

task=h2r_io.load_task(os.environ['T'])
model=mj.MjModel.from_xml_path(os.environ['T']+'/scene.xml')
m=model
d=mj.MjData(m)
d.qpos[43:46]=[1,1,1]
mj.mj_forward(m,d)
ids=np.array([4,6,8,9,11,13,14,15,17,19,20,21,23,25,26,27,29,32,33,34,36])
ref=task.demo.hands['left'].joints_m[:,[0,13,14,15,16,1,2,3,17,4,5,6,18,10,11,12,19,7,8,9,20]]
p,quat=task.demo.part_pose('target')
r=R.from_quat(quat[:,[1,2,3,0]])
delta=r*r[0].inv()
ref0=(ref-p[:,None])@delta.as_matrix()+p[0]
refg=ref0[33:103].mean(0)
def geom(i):
 g=m.geom(i)
 me=m.mesh(g.dataid[0])
 return m.mesh_vert[me.vertadr[0]:me.vertadr[0]+me.vertnum[0]]@d.geom_xmat[i].reshape(3,3).T + d.geom_xpos[i]
v=geom(28)
ctr=v.mean(0)
ax=np.linalg.svd(v-ctr)[2][0]
if ax[1]<0:ax=-ax
ex=np.cross(ax,[0,0,1])
ex/=np.linalg.norm(ex)
ez=np.cross(ex,ax)
frame=np.stack([ex,ax,ez],1)
def toq(x):
 return np.r_[x[:3],R.from_rotvec(x[3:6]).as_quat()[[3,0,1,2]],x[6:]]
def pose(x):
 d.qpos[14:43]=toq(x)
 mj.mj_kinematics(m,d)
 mj.mj_comPos(m,d)
 mj.mj_camlight(m,d)
 mj.mj_fwdPosition(m,d)
 return d.xpos[ids].copy()
def grasp(x=.036,z=.085,a=48,y=0,q=[1.45,0,.7,0,.25,.75,0,1.5,1]*1):
 rot=frame@R.from_euler('y',-a,degrees=True).as_matrix()@np.diag([1,-1,-1])
 finger=np.r_[q[:5],q[5:],q[5:],q[5:],0,q[5:]]
 return np.r_[ctr-rot@np.array([x,y,z]),R.from_matrix(rot).as_rotvec(),finger]
def info(x):
 h=pose(x)
 rot=R.from_rotvec(x[3:6]).as_matrix()
 print("x",x.round(4))
 print("handle in palm",((ctr-x[:3])@rot*1000).round(2),ax@rot)
 print(np.c_[(h*1000).round(),((h-x[:3])@rot*1000).round(),(refg*1000).round(),np.linalg.norm(h-refg,axis=1)*1000].astype(int))
 print("err",np.linalg.norm(h-refg,axis=1).mean()*1000,np.linalg.norm(h[4::4]-refg[4::4],axis=1).mean()*1000)
 print("collide",[(int(c.geom1),int(c.geom2),round(c.dist*1000,2)) for c in d.contact if max(c.geom1,c.geom2)>=52])
 for i in range(52,106):
  if m.geom_contype[i]:
   line=np.zeros(6)
   dist=mj.mj_geomDistance(m,d,28,i,.3,line)
   print(i,m.geom(i).name,round(dist*1000,2),((line[:3]-ctr)@frame*1000).round(),((line[3:]-ctr)@frame*1000).round())
if __name__=='__main__':
 print("handle",ctr,frame)
 print(((v-ctr)@frame).min(0),((v-ctr)@frame).max(0))
 print("refg",((refg-ctr)@frame*1000).round(1))
 info(grasp())
