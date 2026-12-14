import os, json, numpy as np, h2r_io, mujoco as mj
from scipy.spatial.transform import Rotation as Rot
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d as blur
from pathlib import Path
from scipy.optimize import least_squares
w=Path(os.environ['W'])
spec=Path((w/'log/metrics').read_text().strip())
s=json.load(open(spec/'metric_spec.json'))
task=h2r_io.load_task(os.environ['T'])
m=mj.MjModel.from_xml_path(str(task.scene_xml))
d=mj.MjData(m)
def rot(q):return Rot.from_quat(q,scalar_first=True)
def quat(r):return r.as_quat(scalar_first=True)
p,q=task.demo.part_pose('tool')
r=rot(q)
h=task.demo.hands['right'].joints_m[:,s['hand_tracking']['mano_indices']]
bodies=[m.body(n).id for n in [s['hands']['right']['wrist_body']]+s['keypoints']['hands']['right']]
def fk(x):
 d.qpos[-29:]=x
 mj.mj_kinematics(m,d)
 mj.mj_comPos(m,d)
 return d.xpos[bodies]
def geom(i):
 mesh=m.mesh(m.geom_dataid[i])
 a=mesh.vertadr[0]
 return m.mesh_vert[a:a+mesh.vertnum[0]]@d.geom_xmat[i].reshape(3,3).T+d.geom_xpos[i]
def local(x,po=p[0],ro=r[0]):return ro.inv().apply(x-po)*1000
def contacts():
 for c in d.contact:
  a,b=c.geom
  if b>=m.body_geomadr[bodies[0]] or a>=m.body_geomadr[bodies[0]]:
   print(m.geom(a).name,m.geom(b).name, round(c.dist*1000,2),local(c.pos).round(1),r[0].inv().apply(c.frame[:3]).round(2))
if __name__=='__main__':
 d.qpos[16]=1.1
 d.qpos[-27]=1.5
 mj.mj_forward(m,d)
 print('base',fk(d.qpos[-29:])-d.qpos[-29:-26])
 print('bounds',m.jnt_range[-22:].T)
 for i in range(3,11):
  v=local(geom(i))
  print(i,v[np.unique(np.r_[v.argmin(0),v.argmax(0)])].round(1))
 for i in np.where((m.geom_bodyid>=bodies[0])&(m.geom_contype!=0))[0]:
  a=geom(i)-d.qpos[-29:-26]
  print(i,m.geom(i).name,(a.min(0)*1000).round(1),(a.max(0)*1000).round(1))
 print('reference',local(h[65],p[65],r[65]).round(1))
 print('surface',list(np.load(spec/'surface_points.npz')))
 print('keyframes',m.key_qpos.shape)
 print('contact',d.ncon)
