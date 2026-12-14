import os
import numpy as np
import mujoco as mj
import h2r_io
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.interpolate import CubicSpline

task=h2r_io.load_task(os.environ['T'])
m=mj.MjModel.from_xml_path(os.environ['T']+'/scene.xml')
d=mj.MjData(m)
d.qpos[14:17]=[0,-1,1]
x,q=task.demo.part_pose('tool')
r=Rot.from_quat(q,scalar_first=True)
h=task.demo.hands['right'].joints_m
digits=['thumb','index','middle','ring','pinky']
tip=np.array([m.body('right_'+s+'_fingertip').id for s in digits])
lo,hi=m.actuator_ctrlrange[-22:].T
def fk(p):
 d.qpos[-29:]=p
 mj.mj_kinematics(m,d)
 mj.mj_camlight(m,d)
 mj.mj_fwdPosition(m,d)
 return d.xpos[tip]
def pose(xyz,R,angles):
 return np.r_[xyz,R.as_quat(scalar_first=True),angles]
def rot(p):
 return Rot.from_quat(p[...,3:7],scalar_first=True)
if __name__=='__main__':
 for a in [[0]*22, [1.4,.1,.5,0,.2]+[.8,0,.7,.3]*3+[0,.8,0,.7,.3]]:
  fk(pose([0,0,1],Rot.identity(),a))
  for i in range(m.body('right_wrist_carriage').id,m.nbody):
   print(m.body(i).name, ((d.xpos[i]-[0,0,1])*1000).round(1))
 print('contact',m.geom_friction[3],m.geom_solref[3],m.geom_solref[127])
 print(m.body_inertia[m.body('right_wrist_carriage').id])
