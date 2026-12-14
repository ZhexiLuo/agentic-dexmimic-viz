from grasp import *
pts=np.load(spec/'surface_points.npz')['points'][0]
def steps(xs):
 y=np.array(xs)
 for i in range(1,len(y)):
  if y[i,3:7]@y[i-1,3:7]<0:y[i,3:7]*=-1
 return y
def normalize(y):
 y[:,3:7]/=np.linalg.norm(y[:,3:7],axis=1,keepdims=True)
 return y
def interp(fs,xs,k,sm=0):
 z=CubicSpline(fs,steps(xs),bc_type="clamped")(k)
 if sm>0:z=blur(z,sm,axis=0)
 return normalize(z)
def feed(xs,mu=1.0):
 vs=np.gradient(np.delete(xs,3,axis=1),axis=0)*300
 rr=rot(xs[:,3:7])
 vv=(rr[:-1].inv()*rr[1:]).as_rotvec()*300
 vs[:,3:6]=np.vstack((vv[0],(vv[1:]+vv[:-1])/2,vv[-1]))
 acc=np.gradient(vs,axis=0)*300
 u=xs.copy()
 ff=np.zeros((len(xs),28))
 for i,x in enumerate(xs):
  d.qpos[-29:]=x
  d.qvel[-28:]=vs[i]
  d.qacc[-28:]=acc[i]
  d.qacc[-26]-=9.81
  mj.mj_kinematics(m,d)
  mj.mj_comPos(m,d)
  mj.mj_comVel(m,d)
  tau=np.empty(m.nv)
  mj.mj_rne(m,d,1,tau)
  ff[i]=tau[-28:]
 ff[:,:3]+=62.41336*vs[:,:3]
 ff[:,3:6]+=4.06153*vs[:,3:6]
 ff[:,6:]=np.tanh(vs[:,6:]*8)*m.dof_frictionloss[-22:]*mu+vs[:,6:]*(-m.actuator_biasprm[-22:,2])
 u[:,:3]+=ff[:,:3]/300
 u[:,3:7]=quat(rr*Rot.from_rotvec(ff[:,3:6]/20))
 u[:,7:]+=ff[:,6:]/m.actuator_gainprm[-22:,0]
 return u
def reset(x):
 mj.mj_resetData(m,d)
 d.qpos[16]=1.4
 d.qpos[-29:]=x
 mj.mj_forward(m,d)
def step(u,kt=1,kr=1,dt=1,dr=1):
 q,v=d.qpos[-29:],d.qvel[-28:]
 d.ctrl[-22:]=u[7:]
 f=d.qfrc_applied[-28:]
 f[:3]=kt*300*(u[:3]-q[:3])-dt*62.41336*v[:3]
 mj.mju_subQuat(f[3:6],u[3:7],q[3:7])
 f[3:6]=kr*20*f[3:6]-dr*4.06153*v[3:6]
 mj.mj_step(m,d)
def metrics(i,x,show=True):
 y=d.qpos[:7]
 delta=rot(y[3:7])*r[i].inv()
 pt=y[:3]-p[i]
 add=np.linalg.norm(rot(y[3:7]).apply(pts)-r[i].apply(pts)+pt,axis=1).mean()*1000
 phi=delta.as_rotvec(degrees=True)
 z=d.qpos[-29:]
 k=fk(z)
 e=np.linalg.norm(k-h[i],axis=1)*1000
 errors=[add,np.linalg.norm(phi),e.mean(),e[fingers].mean()]
 if show:
  contact=set()
  for c in d.contact:
   a,b=sorted(c.geom)
   if 3<=a<=26:contact.add(int(b))
   if a==0 and 3<=b<=26:contact.add(0)
   if a==0 and b>=107:contact.add(-1)
  print('%3i'%i,' '.join('%3i'%round(t) for t in errors),np.rint(pt*1000).astype(int),phi.round(1),np.rint((z[:3]-x[:3])*1000).astype(int),sorted(contact))
 return errors
def simulate(fs,xs,us,pr=2,stop=131,fn=None):
 reset(xs[0])
 out=[]
 for j,(x,u) in enumerate(zip(xs,us)):
  i=round(fs[j])
  if i>stop:break
  if j%10==0:out.append(metrics(i,x,pr and i%pr==0))
  if fn is not None:u=fn(j,i,x,u)
  step(u)
 return np.array(out)
