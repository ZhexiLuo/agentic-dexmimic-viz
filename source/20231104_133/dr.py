from lift import *
import ctypes as ct, json, copy, time
run=Path('batches/20261214-123531-tracking/rollouts/tracking-sim-dr')
params=np.load(run/'effective_physics.npz')
lib=ct.CDLL('./roll.so')
fn=lib.forward
ptr=ct.c_void_p
fn.argtypes=[ptr,ptr,ct.c_int,ct.c_int]+[ptr]*6
fn.restype=None
template=mj.MjModel.from_xml_path(str(run/'materialized.xml'))
class Env:
 def __init__(self,k):
  M=self.m=copy.copy(template)
  for name,v in params.items():
   if name=='kp':
    M.actuator_gainprm[:,0]=v[k]
    M.actuator_biasprm[:,1]=-v[k]
   elif name=='kd':M.actuator_biasprm[:,2]=-v[k]
   elif name=='pose_servo_gains':self.gains=v[k].copy()
   else:getattr(M,name)[:]=v[k]
  self.d=mj.MjData(M)
  mj.mj_setConst(M,self.d)
  self.path=run/f"seed-{100+k}"
  spec=json.loads((self.path/'randomization.json').read_text())
  self.bias=np.array([spec['observation_bias']['finger_joint_rad'][s] for s in t.robot.semantics['actuator_joint_names']])
  lag=np.full(1460,-1,dtype=np.int32)
  for x in spec["action_delays"]:
   i=x["delivery_tick"]
   lag[i]=max(lag[i],x["submitted_tick"])
  self.lag=np.maximum.accumulate(lag)
  self.lag[self.lag<0]=1451
  self.perturb=np.zeros((1451,12))
  for x in spec['force_events']:
   if x['applied']:self.perturb[x['start_tick']:x['end_tick'],:6]=x['wrench']
 def reset(self,initial):
  mj.mj_resetData(self.m,self.d)
  self.d.qpos[:14]=np.hstack(list(t.initial_object_state['object_roots'].values()))
  self.d.qpos[14:]=initial.ravel()
  self.initial=initial
 def forward(self,plan,start=0,end=145):
  out=np.empty((end-start+1,140))
  plan=np.concatenate([plan,self.initial[None]]).astype('d')
  fn(self.m._address,self.d._address,start*10,end*10,*[x.ctypes.data for x in [plan,self.gains,self.bias,self.lag,self.perturb,out]])
  return out

def measure(out,start=0):
 s=slice(start,start+len(out))
 e=norm(out[:,14:].reshape(-1,2,21,3)*1000-hands[:,s].transpose(1,0,2,3),axis=-1)
 r=Rot.from_matrix(mat(out[:,3:7]))
 return np.c_[e.mean(2),e[:,:,tips].mean(2),norm(out[:,:3]*1000-p[s],axis=1),(r.inv()*Rot.from_matrix(mat(qref[s]))).magnitude()*57.3,r.as_euler('xyz',degrees=True)[:,0],out[:,:3]*1000-p[s]]
def padded(initial,targets):
 return np.concatenate([initial[None],targets]).astype('f').astype('d')[1:]
if __name__=='__main__':
 plan=np.load('plan.npz')
 for k in range(5):
  env=Env(k)
  env.reset(plan['initial'])
  before=time.time()
  out=env.forward(padded(plan['initial'],plan['targets']))
  print('time',time.time()-before)
  actual=np.load(env.path/'physical.npz')['object_tool_pose']
  print(k,measure(out).max(0)[:6].round(2))
  print('objpos',norm(out[:,:3]-actual[:,:3],axis=1)[::10].__mul__(1000).round(2))
  print('roll',measure(out)[::10,6].round().astype(int),Rot.from_matrix(mat(actual[:,3:])).as_euler('xyz',degrees=True)[::10,0].round().astype(int))
  score=run.parents[1]/f'reports/scores/seed-{100+k}'
  sc=np.load(score/'frame_metrics.npz')
  if k==0: print(sc.files)
  print('official',sc['tracking_pass'].all(),*[np.round(sc[x].max(0),4) for x in ['hand_keypoint_error_m','fingertip_error_m','object_surface_error_m']])
