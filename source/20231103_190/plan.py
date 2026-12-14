from brush import *
from pathlib import Path
def prepare():
 d.qpos[:]=m.qpos0
 left=[]
 for h in [0,1]:
  path=[]
  prev=None
  for i,t in enumerate(ref[h]):
   a=t.copy()
   a[:,2]=np.maximum(a[:,2]+5,765)
   if h==0:
    a[:,1]-=np.interp(i,[15,26,82,96],[0,17,17,0])
    a[:,0]+=np.interp(i,[15,26,82,96],[0,7,7,0])
   elif 22<=i<=95:
    path.append(path[-1])
    if i==95:prev=None
    continue
   if prev is None:prev=solve(a,h)
   x=solve(a,h,x=prev,n=14,reg=10)
   x=solve(a,h,x=x,n=14,reg=6,pen=5)
   path.append(x)
   prev=x
  path=np.array(path)
  for i in range(1,len(path)):
   if np.linalg.norm(path[i,3:6]-path[i-1,3:6])>np.pi:
    path[i,3:6]*=1-2*np.pi/np.linalg.norm(path[i,3:6])
  left.append(path)
  d.qpos[:]=m.qpos0
 np.save('free.npy',left)
def grasp(args,k=10):
 x=grab(*args)
 op=adjust(x,[[0,-17,3],[0,17,3],[0,13,3]])
 cl=adjust(x,np.array([[0,1,0],[0,-.8,0],[0,-.6,0]])*k)
 return x,op,cl
def mix(t,keys):
 return np.interp(t,*zip(*keys))
def plan(g,sig=1.12,offset=(10,2,1),ry=2,scale=.95):
 left,right=np.load('free.npy')
 x,op,cl=g
 for i in range(15,102):
  a=mix(i,[(15,0),(22,1),(94,1),(101,0)])
  b=mix(i,[(24,0),(28,1),(86,1),(91,0)])
  c=mix(i,[(31,0),(37,1),(79,1),(87,0)])
  height=mix(i,[(15,18),(21,14),(24,0),(31,0),(87,0),(91,6),(96,23)])
  pos=(1-c)*np.array([123,52,786])+c*(p[i]+offset)
  pos[2]+=height
  R=Rot.from_euler('z',-35,degrees=True)
  delta=(r[i]*R.inv()).as_rotvec()
  A=Rot.from_rotvec(c*(delta*np.array([.7,.85,scale])+np.deg2rad([0,ry,4])))*R
  y=world(x,pos,A)
  y[6:]=b*cl[6:]+(1-b)*op[6:]
  if np.linalg.norm(y[3:6]-right[20,3:6])>np.pi:
   y[3:6]*=1-2*np.pi/np.linalg.norm(y[3:6])
  if i>=90:
   right[i]=right[max(i,96)]
  right[i]+=(y-right[i])*a
  right[i,:3]+=R.apply([mix(i,[(15,0),(18,2),(22,-2),(25,0)]),mix(i,[(15,0),(18,25),(21,21),(23,10),(26,0)]),mix(i,[(15,0),(17,14),(19,17),(21,1),(24,0),(27,2),(32,2),(35,0)])])
 left[:,1]+=np.interp(np.arange(105),[18,28,80,96],[0,6,6,0])
 return np.stack([smooth(left,1.35,axis=0),smooth(right,sig,axis=0)])
def dynamics(path):
 t=np.arange(1041)/300
 traj=CubicSpline(np.arange(105)/30,path,axis=1,bc_type='clamped')(t)
 qpos=np.tile(m.qpos0,(1041,1))
 for h,a in enumerate([14,43]):
  X=traj[h]
  qpos[:,a:a+29]=np.c_[X[:,:3]*.001,quat(rot(X)),X[:,6:]]
 vel=np.zeros((len(t),m.nv))
 for i in range(1040):
  mj.mj_differentiatePos(m,vel[i+1],1/300,qpos[i],qpos[i+1])
 acc=np.diff(vel,axis=0,append=vel[-1:])*300
 forces=vel.copy()
 for i in range(len(t)):
  d.qpos[:]=qpos[i]
  d.qvel[:]=vel[i]
  mj.mj_kinematics(m,d)
  mj.mj_comPos(m,d)
  mj.mj_comVel(m,d)
  mj.mj_makeM(m,d)
  mj.mj_mulM(m,d,forces[i],acc[i])
  bias=np.empty(m.nv)
  mj.mj_rne(m,d,0,bias)
  mj.mj_passive(m,d)
  forces[i]+=bias-d.qfrc_gravcomp
 return qpos,vel,forces
def command(qpos,vel,forces):
 out=qpos[:,14:].reshape(-1,2,29).copy()
 for h,(a,b) in enumerate([(14,12),(43,40)]):
  gains=list(task.robot.semantics['pose_servos'].values())[h]
  off=forces[:,b:b+6].copy()
  off[:,:3]=(off[:,:3]+vel[:,b:b+3]*gains['kd_translation'])/300
  off[:,3:]=(off[:,3:]+vel[:,b+3:b+6]*gains['kd_rotation'])/20
  
  out[:,h,:3]+=off[:,:3]
  out[:,h,3:7]=quat(Rot.from_quat(out[:,h,3:7],scalar_first=True)*Rot.from_rotvec(off[:,3:]))
  g=slice(h*22,h*22+22)
  out[:,h,7:]+=(forces[:,b+6:b+28]-vel[:,b+6:b+28]*m.actuator_biasprm[g,2])/m.actuator_gainprm[g,0]
  out[:,h,7:]=out[:,h,7:].clip(*m.actuator_ctrlrange[g].T)
 return out
if __name__=='__main__':
 if not Path('free.npy').exists():prepare()
 for idx,args in enumerate([(10,13,38),(4,0,30),(8,6,36),(15,14,39),(10,10,34, -9,6,13,13,13,14)]):
  g=grasp(args)
  np.save(f'g{idx}.npy',g)
  print(idx,test(g[0],g[2],g[1],False))
