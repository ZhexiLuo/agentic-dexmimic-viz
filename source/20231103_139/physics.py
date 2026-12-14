from tune import *
from copy import copy
base=Path(Path('log/first').read_text().strip())/'rollouts/brush-sim-dr'
physical=np.load(base/'effective_physics.npz')
model=mj.MjModel.from_xml_path(str(base/'materialized.xml'))
left_bodies=[model.body(n).id for n in [s['hands']['left']['wrist_body']]+s['keypoints']['hands']['left']]
lh=task.demo.hands['left'].joints_m[:,s['hand_tracking']['mano_indices']]
surface=np.load(spec/'surface_points.npz')['points']
def targets(file):
 plan=np.load(file)
 return plan['initial'],plan['targets'] if 'targets' in plan else plan['commands']
class Env:
 def __init__(self,row):
  self.m=M=copy(model)
  self.index=row
  self.gains=physical['pose_servo_gains'][row]
  for name in physical:
   val=physical[name][row]
   if name=='kp':
    M.actuator_gainprm[:,0]=val
    M.actuator_biasprm[:,1]=-val
   elif name=='kd':M.actuator_biasprm[:,2]=-val
   elif name!='pose_servo_gains':getattr(M,name)[:]=val
  self.d=D=mj.MjData(M)
  mj.mj_setConst(M,D)
  directory=base/f'seed-{100+row}'
  rand=json.load(open(directory/'randomization.json'))
  bias=rand['observation_bias']['finger_joint_rad']
  self.bias=np.array([bias[model.joint(j).name] for j in range(2,model.njnt) if j not in [2,25]])
  self.delay=np.zeros(1311,dtype=int)
  for j,e in enumerate(rand['action_delays']):
   if e['delivery_tick']<1311:self.delay[e['delivery_tick']]=j
  self.delay=np.maximum.accumulate(self.delay)
  dist=np.load(directory/'disturbance.npz')
  self.wrench=np.repeat(dist['wrench'],10,axis=0)
  self.ref=np.load(directory/'physical.npz')
  self.truth=np.c_[self.ref['object_tool_pose'],self.ref['object_target_pose'],self.ref['robot_q']]
  self.g=np.repeat(self.gains.reshape(-1,4),3,axis=0)
 def simulate(self,left,right,end=131,detail=False,fn=None):
  M,D=self.m,self.d
  mj.mj_resetData(M,D)
  D.qpos[14:43]=left[0]
  D.qpos[43:]=right[0]
  L=left[1]
  U=right[1]
  states=np.zeros((end+1,M.nq))
  states[0]=D.qpos
  ctrl=np.zeros((1311,44))
  ctrl[:len(L),:22]=L[:,7:]
  ctrl[:len(U),22:]=U[:,7:]
  ctrl=np.clip(ctrl-self.bias,*M.actuator_ctrlrange.T).astype(np.float32)
  A,B=self.gains
  a=D.qfrc_applied[12:18]
  b=D.qfrc_applied[40:46]
  qa=D.qpos[14:21]
  qb=D.qpos[43:50]
  va=D.qvel[12:18]
  vb=D.qvel[40:46]
  for j in range(end*10):
   t=self.delay[j]
   if fn is not None:fn(j,D,L,U,ctrl)
   D.ctrl[:]=ctrl[t]
   D.xfrc_applied[1:3]=self.wrench[j]
   mj.mju_subQuat(a[3:],L[t,3:7],qa[3:])
   mj.mju_subQuat(b[3:],U[t,3:7],qb[3:])
   a[:3]=A[0]*(L[t,:3]-qa[:3])-A[1]*va[:3]
   b[:3]=B[0]*(U[t,:3]-qb[:3])-B[1]*vb[:3]
   a[3:]=A[2]*a[3:]-A[3]*va[3:]
   b[3:]=B[2]*b[3:]-B[3]*vb[3:]
   mj.mj_step(M,D)
   if j%10==9:states[j//10+1]=D.qpos
  return states
def analyze(states):
 n=len(states)
 kps=np.empty((n,2,21,3))
 for i,row in enumerate(states):
  d.qpos[:]=row
  mj.mj_kinematics(m,d)
  kps[i,0]=d.xpos[left_bodies]
  kps[i,1]=d.xpos[bodies]
 err=np.linalg.norm(kps-np.stack([lh,h],axis=1)[:n],axis=-1)*1000
 result=np.zeros((n,8))
 for j,(pp,rr) in enumerate([(p,r),(pk,rk)]):
  y=states[:,7*j:7*j+7]
  dr=rot(y[:,3:7])
  ang=(dr*rr[:n].inv()).magnitude()*180/np.pi
  add=np.linalg.norm((dr.as_matrix()-rr[:n].as_matrix())@surface[j].T+(y[:,:3]-pp[:n])[:,:,None],axis=1).mean(1)*1000
  result[:,j]=add
  result[:,j+2]=ang
 result[:,4:6]=err.mean(-1)
 result[:,6:8]=err[:,:,fingers].mean(-1)
 return result
def check(env,left,right,pr=False,end=131):
 st=env.simulate(left,right,end)
 err=analyze(st)
 print(env.index,err.max(0).round(1),err.argmax(0))
 if pr:
  diff=(st-env.truth[:end+1])*1000
  print('diff max for arm/obj',np.max(np.abs(diff[[10,20,24,27,30,33,40,60,80,100]][:,[0,1,2,7,8,9,43,44,45]]).reshape(-1,3,3),axis=2).round(2).T)
 return st,err
if __name__=='__main__':
 print(model.nq,model.nbody,physical['kp'][0,:4],physical['kd'][0,:4],physical['pose_servo_gains'][0])
 print('wrench',np.load(base/'seed-100/disturbance.npz')['bodies'])
 for i in range(5):
  env=Env(i)
  check(env,targets('first/left.npz'),targets('first/right.npz'),True)
