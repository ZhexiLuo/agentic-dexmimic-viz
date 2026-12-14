from approach import *
from shutil import copyfile
from scipy.ndimage import gaussian_filter1d
base=Path('20261214-123352-first/rollouts/tracking-sim-dr')
def adjust():
 data=np.load('base.npz')
 q=data['q']
 rot=lambda z:Rot.from_quat(z[:,3:7],scalar_first=True)
 actual=[]
 fingers=[]
 for name in sorted(base.glob('seed-*/physical.npz')):
  pack=np.load(name)
  actual.append((r.inv()*rot(pack['object_tool_pose'])).as_rotvec())
  points=[]
  for row in pack['robot_q']:
   d.qpos[14:]=row
   mj.mj_kinematics(m,d)
   points.append(d.xpos[ids[tips]])
  fingers.append(points)
 vec=np.mean(actual,axis=0)
 points=np.mean(fingers,axis=0)
 residual=h[:,tips].mean(1)-points.mean(1)
 for j in [42,50,60,61,62,68,78,86,88,94,100,108]:
  print(j,np.rad2deg(np.array(actual)[:,j]).round(1).T,'hand',np.round(residual[j]*1000,1))
 def interp(v,s):
  return CubicSpline(np.arange(109),smooth(v,s,axis=0))(tt)
 ramp=blend(45,56)*blend(108,102)
 vec[99:]=vec[98]
 basis=rot(q)*Rot.from_rotvec(np.load('v1.npz')['x'][3:6]).inv()
 correction=Rot.from_rotvec(basis.apply(-interp(vec,3.5)*.86*ramp))
 wrist_to_tip=rot(q).apply(interp(rot(q[::10]).inv().apply(points.mean(1)-q[::10,:3]),2))
 q[:,:3]+=wrist_to_tip-correction.apply(wrist_to_tip)
 q[:,3:7]=(correction*rot(q)).as_quat(scalar_first=True)
 q[:,:3]+=interp(residual,1.5)*.3*blend(35,41)*blend(100,94)
 np.savez('right',q=q,u=data['u'])
if __name__=='__main__':adjust()
