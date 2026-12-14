from lab import *
fingers=np.array([4,8,12,16,20])
lo,hi=m.jnt_range[-22:].T
x0=np.r_[[-.10,.024,.056],quat(Rot.from_matrix(np.array([[0.,.7,.7],[0.,.7,-.7],[-1.,0.,0.]]))),[1.4,0,.55,0,.6],np.tile([.63,0,1.4,.93],3),[.11,.65,0,1.4,1.]]
def world(x,po=p[0],ro=r[0]):return np.r_[ro.apply(x[:3])+po,quat(ro*rot(x[3:7])),x[7:]]
def inv(x,po=p[0],ro=r[0]):return np.r_[ro.inv().apply(x[:3]-po),quat(ro.inv()*rot(x[3:7])),x[7:]]
def plus(x,dx):
 y=x.copy()
 y[:3]+=dx[:3]*.001
 y[3:7]=quat(rot(y[3:7])*Rot.from_rotvec(dx[3:6]*.01))
 y[7:]=np.clip(y[7:]+dx[6:]*.01,lo,hi)
 return y
def solve(x,target,weight,reg=3,its=40,collision=None,prior=None):
 if prior is None:prior=x
 for it in range(its):
  points=fk(x)
  J=np.empty((len(points),3,m.nv))
  for j,b in enumerate(bodies):mj.mj_jacBody(m,d,J[j],None,b)
  J=J[:,:,-28:]*10
  J[:,:,:3]*=.1
  A=[(J*weight[:,None,None]).reshape(-1,28)]
  B=[((target-points)*1000*weight[:,None]).ravel()]
  A.append(np.eye(28)[6:]*reg*.01)
  B.append((prior[7:]-x[7:])*reg)
  if collision is not None:collision(A,B,it)
  A=np.vstack(A)
  B=np.concatenate(B)
  step=A.T@A+np.eye(28)*(.12 if it<5 else .008)
  dx=np.linalg.solve(step,A.T@B)
  active=np.zeros(22,dtype=bool)
  vv0=np.zeros(22)
  for _ in range(22):
   z=x[7:]+dx[6:]*.01
   clipped=((z<lo)|(z>hi))&~active
   if not clipped.any():break
   active |= clipped
   ids=np.flatnonzero(active)+6
   vv0[clipped]=(np.clip(z,lo,hi)-x[7:])[clipped]*100
   vv=vv0[active]
   C=step.copy()
   C[ids]=np.eye(28)[ids]
   rhs=A.T@B
   rhs[ids]=vv
   dx=np.linalg.solve(C,rhs)
  x=plus(x,dx*min(.75,25/np.abs(dx).max()))
 return x
mean=np.mean([local(h[i],p[i],r[i]) for i in range(41,87)],axis=0)
goal=mean.copy()
goal[fingers]=[[-10,4,-4],[9,-5,-21],[-14,-6,-22],[-40,-21,-22],[-64,-22,-21]]
goal[[3,7,11,15,19]]=[[-31,16,12],[8,-30,-20],[-13,-32,-19],[-35,-43,-10],[-58,-44,-9]]
def show(x):
 u=local(fk(x))
 print('pose',inv(x).round(4))
 print('kp',np.rint(u).astype(int).tolist())
 mj.mj_forward(m,d)
 for i in [113,115,117,123,125,127,133,135,137,145,155]:
  v=local(geom(i))
  print(i,v.min(0).round(1),v.max(0).round(1))
 contacts()
W=np.ones(21)
W[fingers]=5
W[fingers-1]=2
d.qpos[16]=1.24
if __name__=='__main__':
 print('init',local(fk(world(x0))).round(1))
 x=solve(world(x0),r[0].apply(goal*.001)+p[0],W,8)
 show(x)
 np.save('grasp0',x)
