from geo import *
from scipy.optimize import minimize
import itertools
names=['hand_C_MC']+[f+'_'+s for f in digits for s in (['MC','PP','DP','fingertip'] if f=='thumb' else ['PP','MP','DP','fingertip'])]
ids=np.array([m.body('right_'+s).id for s in names])
ref=h[:,[0,13,14,15,16,1,2,3,17,4,5,6,18,10,11,12,19,7,8,9,20]]
base=r[0]*Rot.from_matrix([[-1,0,0],[0,0,1],[0,1,0]])
U=base.as_matrix()
loc=(r*r[0].inv()*base).inv()
href=np.einsum('tij,tkj->tki',loc.as_matrix(),ref-x[:,None])*1000
H=href[30:121].mean(0)
T=np.arange(4,21,4)
pads=np.arange(117,158,10)
pads[-1]=159
segments=[107,110,113,115,117,119,121,123,125,127,129,131,133,135,137,139,141,143,145,147,149,151,153,155,157,159]
jac0=np.zeros((3,m.nv))
def local(y):
 return (y-x[0])@U*1000
def posture(z):
 return pose(x[0]+U@z[:3]*.001,base*Rot.from_rotvec(z[3:6]*.01),z[6:]*.02)
def encode(p):
 return np.r_[local(p[:3]),(base.inv()*rot(p)).as_rotvec()*100,p[7:]*50]
def jac(i,y,L):
 mj.mj_jac(m,d,jac0,None,y,i)
 return jac0[:,-28:]@L
def optimize(p0,goal=H,pad=None,avoid=1.0,weights=None,post=None,reg=.025,its=120,extra=None,grip=2):
 z0=encode(p0)
 if post is None:post=z0
 if weights is None:weights=np.where(np.arange(21)%4==0,1.4,.6)
 L=np.eye(28)*20
 L[:3,:3]=U
 margin=m.geom_margin.copy()
 m.geom_margin[segments]=avoid*.001
 def fun(z):
  p=posture(z)
  d.qpos[-29:]=p
  mj.mj_kinematics(m,d)
  mj.mj_comPos(m,d)
  mj.mj_camlight(m,d)
  mj.mj_fwdPosition(m,d)
  L[3:6,3:6]=Rot.from_quat(p[3:7],scalar_first=True).as_matrix().T@base.as_matrix()@so3jac(z[3:6]/100)*10
  err=local(d.xpos[ids])-goal
  cost=(err**2*weights[:,None]).sum()+reg**2*((z-post)**2).sum()
  grad=reg**2*(z-post)
  for i,e in zip(ids,(err*weights[:,None])@U.T):
   grad+=e@jac(i,d.xpos[i],L)
  if pad is not None:
   for i,g in enumerate(pads):
    y=d.geom_xpos[g]
    e=(local(y)-pad[i])
    cost+=grip*e@e
    grad+=grip*(e@U.T)@jac(m.geom_bodyid[g],y,L)
  for c in d.contact:
   a,b=c.geom
   if max(a,b)<107:continue
   gap=c.dist*1000-avoid
   if gap>=0:continue
   coeff=100 if min(a,b)<107 else 25
   cost+=coeff*gap**2
   grad+=coeff*gap*c.frame[:3]@(jac(m.geom_bodyid[b],c.pos,L)-jac(m.geom_bodyid[a],c.pos,L))
  return cost*.5,grad
 res=minimize(fun,z0,jac=True,method='L-BFGS-B',bounds=[(None,None)]*6+list(zip(lo*50,hi*50)),options=dict(maxiter=its,ftol=1e-9))
 m.geom_margin[:]=margin
 return posture(res.x),res.fun
def so3jac(w):
 a=np.linalg.norm(w)
 if a<.0001:return np.eye(3)
 b,c,e=w/a
 K=np.array([[0,-e,c],[e,0,-b],[-c,b,0]])
 return np.eye(3)+(1-np.cos(a))/a*K+(1-np.sin(a)/a)*K@K
def start(angle=-2.3,yaw=0,roll=0):
 return pose(x[0]+U@[.11,-.06,.08],base*Rot.from_euler('ZYX',[yaw,angle,roll]),[1.4,.1,.5,0,.2]+[.8,0,.7,.3]*3+[0,.8,0,.7,.3])
def detail(p,verbose=False):
 fk(p)
 y=local(d.xpos[ids])
 a=local(d.geom_xpos[pads])
 normals=(d.geom_xpos[pads]-d.geom_xpos[pads-2])@U*1000
 err=np.linalg.norm(y-H,axis=1)
 print('mean,tip',err.mean().round(1),err[T].mean().round(1),'wrist',y[0].round(1),'rot',(base.inv()*rot(p)).as_matrix().round(2).tolist())
 print('pads',a.round().astype(int).tolist(),'norm',normals.round().astype(int).tolist())
 if verbose:print('joints',p[7:].round(2),'hand',y.round().astype(int))
 print('contacts',[(int(c.geom1),int(c.geom2),round(c.dist*1000,1)) for c in d.contact if max(c.geom)>105][:15])
if __name__=='__main__':
 print('H',H.round(0))
 for i in range(3,27):
  fk(start())
  print(i,local(d.geom_xpos[i]).round(0), (m.geom_size[i]*1000).round())
 for j,(angle,yaw,roll) in enumerate([( -2.3,-.6,0),(-2.9,0,1),(-2.4,0,1.5),(2.4,.2,0),(2,0,-1.8),(3,1,1.2)]):
  p=start(angle,yaw,roll)
  pad=np.array([[51,-8,-3],[-10,10,-4],[-20,-9,-4],[-30,-28,-4],[-18,-46,-4]])
  p,c=optimize(p,pad=pad,grip=8,avoid=.3)
  print(j,c)
  detail(p,j==0)
  np.save(f'grasp{j}',p)
