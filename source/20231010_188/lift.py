from pinch import *
kp=m.actuator_gainprm[-22:,0]
kd=-m.actuator_biasprm[-22:,2]
def sim(init,u,returnq=False,mu=1,trace=False):
 mj.mj_resetData(m,d)
 d.qpos[14:17]=[0,-1,1]
 d.qpos[-29:]=init
 rel=np.zeros(3)
 out=np.empty((len(u),m.nq))
 m.geom_friction[2:,0]=mu
 for i,target in enumerate(u):
  out[i]=d.qpos
  mj.mju_subQuat(rel,target[3:7],d.qpos[-26:-22])
  d.qfrc_applied[-28:-25]=300*(target[:3]-d.qpos[-29:-26])-62.413*d.qvel[-28:-25]
  d.qfrc_applied[-25:-22]=20*rel-4.062*d.qvel[-25:-22]
  d.ctrl[-22:]=target[7:]
  mj.mj_step(m,d)
  if trace and i in (0,10,30,60,90,120,180,240,300,450,600,900,1100):
   print(i,local(d.qpos[:3]).round(),(base.inv()*rot(d.qpos)*r[0].inv()*base).as_rotvec().round(2),[(int(c.geom1),int(c.geom2),round(c.dist*1e3,1)) for c in d.contact if 2<=min(c.geom)<27 and max(c.geom)>=107][:16])
 return out
def squeeze(p,forces,geom=pads):
 fk(p)
 tau=np.zeros(22)
 for f,g in zip(forces,geom):
  mj.mj_jac(m,d,jac0,None,d.geom_xpos[g],m.geom_bodyid[g])
  tau+=(U@f)@jac0[:,-22:]
 return tau/kp
def feed(ps,load=0):
 dt=1/300
 cmds=ps.copy()
 def vel(a):return np.gradient(a,dt,axis=0)
 def servo(a,k,b,mass):
  v=vel(a)
  return (v*b+vel(v)*mass)/k
 cmds[:,:3]+=servo(ps[:,:3],300,62.41,3.25)
 cmds[:,2]+=load*.006
 R=rot(ps)
 wr=(R[:-1].inv()*R[1:]).as_rotvec()/dt
 w=np.vstack([wr,wr[-1]])
 cmds[:,3:7]=(R*Rot.from_rotvec((w*4.06+vel(w)*.206)/20)).as_quat(scalar_first=True)
 cmds[:,7:]+=servo(ps[:,7:],kp,kd,m.dof_armature[-22:])
 return cmds
def trial(p,forces,trace=False,mu=1,n=420):
 dq=squeeze(p,forces)
 u=np.tile(p,(n,1))
 t=np.arange(n)
 u[:,2]+=0.14*(.5-.5*np.cos(np.pi*np.clip((t-65)/170,0,1)))
 cmds=feed(u,np.clip((t-50)/25,0,1))
 cmds[:,7:]=np.clip(cmds[:,7:]+np.clip(t/25,0,1)[:,None]*dq,lo,hi)
 s=sim(p,cmds,mu=mu,trace=trace)
 dp=local(s[:,:3]-u[:,:3]+p[:3])
 dr=(base.inv()*rot(s)*r[0].inv()*base).as_rotvec()*57.3
 if trace:print('qdelta',dq.round(2),'actual', (s[120,-22:]-p[7:]).round(2))
 return dp,dr
def run(arg):
 name,force=arg
 p=np.load(name+'.npy')
 dp,dr=trial(p,np.array(force))
 return name, np.r_[dp[120],dr[120],dp[-1],dr[-1]].round().astype(int).tolist()
if __name__=='__main__':
 import multiprocessing as mp
 fs=np.array([[8,0,1],[-3,0,.5],[-3,0,.5],[-2,0,.5],[0,0,0]])
 with mp.Pool(5) as pool:
  for res in pool.imap(run,[(name,fs*(1 if name.startswith('pinch') else -1)) for name in ['pinch1','pinch0','pinch2']+['gs%d'%i for i in range(12)]]):
   print(res)
 trial(np.load('pinch1.npy'),fs,True)
