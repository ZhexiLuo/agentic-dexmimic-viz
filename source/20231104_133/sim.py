from plan import *

def align(U):
 for i in range(1,len(U)):
  if U[i,3:7]@U[i-1,3:7]<0:U[i,3:7]*=-1
 return U

def world(h,U):
 u=U.copy()
 u[:,:3]=(wp+np.einsum('kij,kj->ki',rot,u[:,:3]))*.001
 u[:,3:7]=quat(rot@mat(u[:,3:7]))
 return align(u)

def make(keys,grip=(2.,2.),smooth=1.35):
 data=mj.MjData(m)
 K=np.tile(m.qpos0,(146,1))
 for h in range(2):
  v=world(h,keys[h])
  v=gf(v,smooth,axis=0)
  v[:,3:7]/=norm(v[:,3:7],axis=1)[:,None]
  K[:,14+29*h:43+29*h]=v
 vel=np.zeros((146,m.nv))
 for i in range(145):mj.mj_differentiatePos(m,vel[i],1/30,K[i],K[i+1])
 acc=np.diff(vel,axis=0,prepend=vel[:1])*30
 vel=(vel+np.roll(vel,1,axis=0))*.5
 target=K[:,14:].reshape(-1,2,29).copy()
 for i in range(146):
  data.qpos[:]=K[i]
  data.qvel[:]=vel[i]
  mj.mj_fwdKinematics(m,data)
  mj.mj_comPos(m,data)
  mj.mj_crb(m,data)
  mj.mj_comVel(m,data)
  data.qacc[:]=acc[i]
  force=np.empty(m.nv)
  mj.mj_rne(m,data,1,force)
  force-=m.dof_M0*0
  force+=m.dof_armature*acc[i]
  for b in range(3,71):
   mj.mj_applyFT(m,data,m.body_mass[b]*m.opt.gravity,np.zeros(3),data.xipos[b],b,force)
  c=np.interp(i,[34,39,117,122],[0,1,1,0])
  for h in range(2):
   for f,(goal,w) in contacts(h,i).items():
    b=base[tips[f]-1]+h*34
    load=rot[i]@np.array([0,-np.sign(goal[1])*grip[h],.2])*c
    mj.mj_applyFT(m,data,load,np.zeros(3),data.xpos[b+2],b,force)
   out=target[i,h]
   s=slice(12+28*h,40+28*h)
   torque=force[s]
   v=vel[i,s]
   out[:3]+=(torque[:3]+62.42*v[:3])/300
   rv=(torque[3:6]+4.065*v[3:6])/20
   out[3:7]=quat(mat(out[3:7])@Rot.from_rotvec(rv*min(1,2.5/(norm(rv)+1e-8))).as_matrix())
   out[7:]+=(torque[6:]-m.actuator_biasprm[:22,2]*v[6:]+.87*m.dof_frictionloss[s][6:]*np.tanh(v[6:]*6))/m.actuator_gainprm[:22,0]
 for h in range(2):align(target[:,h])
 return K[0,14:].reshape(2,29),target,K

def dense(target):
 ctrl=CubicSpline(np.arange(146),target)(np.arange(1451)*.1)
 ctrl[:,:,3:7]/=norm(ctrl[:,:,3:7],axis=-1,keepdims=True)
 ctrl[:,:,7:]=np.clip(ctrl[:,:,7:],lo,hi)
 return ctrl

def test(start,target,K,verbose=True,stop=145,ctrlfn=None):
 data=mj.MjData(m)
 data.qpos[14:]=start.ravel()
 ctrl=dense(target)
 record=[]
 for k in range(stop*10+1):
  u=ctrl[k].copy()
  if ctrlfn:u=ctrlfn(k,u,data)
  for h in range(2):
   q=data.qpos[14+29*h:43+29*h]
   v=data.qvel[12+28*h:40+28*h]
   F=data.qfrc_applied[12+28*h:40+28*h]
   F[:3]=300*(u[h,:3]-q[:3])-62.42*v[:3]
   mj.mju_subQuat(F[3:6],u[h,3:7],q[3:7])
   F[3:6]=20*F[3:6]-4.065*v[3:6]
   data.ctrl[h*22:h*22+22]=u[h,7:]
  mj.mj_step(m,data)
  if k%10:continue
  i=k//10
  pos=data.xpos[1]*1000
  r=Rot.from_matrix(data.xmat[1].reshape(3,3))
  ang=r.as_euler('xyz',degrees=True)
  err=(r.inv()*Rot.from_matrix(mat(qref[i]))).magnitude()*57.3
  pts=data.xpos[np.array([base,base+34])]*1000
  E=norm(pts-hands[:,i],axis=-1)
  c={}
  for n,x in enumerate(data.contact):
   b1,b2=m.geom_bodyid[x.geom]
   if min(b1,b2)!=1:continue
   f=np.zeros(6)
   mj.mj_contactForce(m,data,n,f)
   b=max(b1,b2)
   c[b]=c.get(b,0)+f[0]
  ee=np.r_[E.mean(1),E[:,tips].mean(1)]
  record.append(np.r_[ee,norm(pos-p[i]),err,(pos-wp[i])@rot[i],ang])
  if verbose and (i%3==0 or 33<i<44):
   print('%3d'%i,'hand',' '.join('%2d'%round(x) for x in ee),'dev',np.round((pos-wp[i])@rot[i],1),'ang',ang.round(1),'contacts',' '.join('%d:%.1f'%item for item in c.items()))
 return np.array(record)
qref=q
if __name__=='__main__':
 keys=np.load("keys.npy")
 start,target,K=make(keys)
 R=test(start,target,K)
 print(R.max(0),R.argmax(0))
