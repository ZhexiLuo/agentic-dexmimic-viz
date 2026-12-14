import numpy as np, h2r_io, os, mujoco as mj
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d as smooth
from pathlib import Path

path=Path(os.environ["T"])
t=h2r_io.load_task(path)
m=mj.MjModel.from_xml_path(str(path/'scene.xml'))
d=mj.MjData(m)
p,quat=t.demo.part_pose('tool')
r=Rot.from_quat(quat,scalar_first=True)
h=t.demo.hands['right'].joints_m[:,[0,13,14,15,16,1,2,3,17,4,5,6,18,10,11,12,19,7,8,9,20]]
local=(h-p[:,None])@r.as_matrix()
np.set_printoptions(precision=3,suppress=True,linewidth=150)
if __name__=='__main__':
 b=m.body('object_tool')
 print(b.mass,b.inertia,b.ipos)
 print('joint ranges',m.jnt_range[-22:].T)
 print('grav',m.body_gravcomp,m.dof_M0[-28:])
 for i in [0,16,22,26,30,32,36,42,52,65,80,98,104,108]:
  print(i,(local[i,[0,4,8,12,16,20]]*1000).round().astype(int).T)
 print('avg\n',(local[37:98].mean(0)*1000).round(), 'std\n',(local[37:98].std(0)*1000).round())
 mesh=m.mesh('tool_visual')
 v=m.mesh_vert[mesh.vertadr[0]:mesh.vertadr[0]+mesh.vertnum[0]]
 mj.mj_forward(m,d)
 pts=((v@d.geom_xmat[2].reshape(3,3).T+d.geom_xpos[2]-p[0])@r[0].as_matrix())*1000
 print('mesh range',pts.min(0),pts.max(0))
 for i in range(-60,60,5):
  a=pts[np.abs(pts[:,2]-i)<2.6]
  if len(a):
   print(i,np.percentile(np.linalg.norm(a[:,:2],axis=1),[0,20,50,80,100]).round(1))
 for i in range(37,71):
  print(i,m.body(i).name, ((d.xpos[i]-d.xpos[37])*1000).round(1))
