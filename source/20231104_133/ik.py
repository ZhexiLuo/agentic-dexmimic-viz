import os,h2r_io,numpy as np,mujoco as mj
from scipy.spatial.transform import Rotation as Rot
t=h2r_io.load_task(os.environ['T'])
d=t.demo
m=mj.MjModel.from_xml_path(os.environ['T']+'/scene.xml')
a=mj.MjData(m)
mj.mj_forward(m,a)
np.set_printoptions(precision=4,suppress=True)

from scipy.ndimage import gaussian_filter1d as gf
from scipy.interpolate import CubicSpline
from numpy.linalg import norm
from pathlib import Path
order=[0,13,14,15,16,1,2,3,17,4,5,6,18,10,11,12,19,7,8,9,20]
hands=np.array([d.hands[s].joints_m[:,order]*1000 for s in t.hand_sides])
p,q=d.part_pose('tool')
p=p*1000
ori=Rot.from_quat(q[:,[1,2,3,0]]).as_euler("xyz",degrees=True)
base=np.array([4,6,8,9,11,13,14,15,17,19,20,21,23,25,26,27,29,32,33,34,36])
tips=np.arange(4,21,4)
lo,hi=m.jnt_range[3:25].T
def mat(q):
 return Rot.from_quat(q[..., [1,2,3,0]]).as_matrix()
def quat(r):
 return Rot.from_matrix(r).as_quat()[..., [3,0,1,2]]
def init(h,j):
 y=(j[5]-j[17])*(2*h-1)
 z=(j[5]+j[9]+j[13]+j[17])/4-j[0]
 x=np.cross(y,z)
 y=np.cross(z,x)
 r=np.array([x/norm(x),y/norm(y),z/norm(z)]).T
 return np.r_[j[0],quat(r),1,0,.4,0,.45,[.6,0,.8,.45]*3,.1,.6,0,.8,.45]

def fk(h,u):
 start=14+29*h
 a.qpos[start:start+29]=u
 a.qpos[start:start+3]/=1000
 mj.mj_kinematics(m,a)
 mj.mj_comPos(m,a)
 return a.xpos[base+34*h]*1000

def jac(h,points,bids):
 js=np.empty((len(points),3,m.nv))
 for j,point,b in zip(js,points,bids):
  mj.mj_jac(m,a,j,None,point/1000,int(b))
 js=js[:,:,12+28*h:40+28*h]
 js[:,:,3:]*=1000
 return js

def delta(u,v):
 return np.r_[v[:3]-u[:3],Rot.from_matrix(mat(u[3:7]).T@mat(v[3:7])).as_rotvec(),v[7:]-u[7:]]
def step(u,dx):
 return np.r_[u[:3]+dx[:3],quat(mat(u[3:7])@Rot.from_rotvec(dx[3:6]).as_matrix()), np.clip(u[7:]+dx[6:],lo,hi)]

geoms=[np.nonzero((m.geom_bodyid>=3+h*34)&(m.geom_bodyid<37+h*34)&(m.geom_contype>0))[0] for h in range(2)]
def mesh(g):
 me=m.mesh(m.geom_dataid[g])
 return m.mesh_vert[me.vertadr[0]:me.vertadr[0]+me.vertnum[0]]*1000
from scipy.spatial import ConvexHull
def hull(g):
 v=mesh(g)
 return v[ConvexHull(v).vertices]
verts={i:hull(i) for i in np.hstack(geoms)}
def points(g):
 return verts[g]@a.geom_xmat[g].reshape(3,3).T+a.geom_xpos[g]*1000
def geomf(g,h):
 return (m.geom_bodyid[g]-34*h)
def gids(h,f):
 return [g for g in geoms[h] if geomf(g,h)==base[tips[f]-1]]
def sidepoints(h,f):
 return np.vstack([points(g) for g in gids(h,f)])

a.qpos[:7]=[0,0,0,1,0,0,0]
a.qpos[7:10]=[2,2,2]
def constrain(h,add,floor,contact):
 mj.mj_fwdPosition(m,a)
 def bound(b,pt,axis,r,w,b2=None,pt2=None):
  j=jac(h,[pt],[b])[0]
  if b2 is not None:j-=jac(h,[pt2],[b2])[0]
  add(axis@j,r,w)
 ft=np.empty(6)
 for g in geoms[h]:
  b=m.geom_bodyid[g]
  if a.geom_xpos[g,2]*1e3-m.geom_rbound[g]*1e3<floor:
   pts=points(g)
   low=pts[pts[:,2].argmin()]
   if low[2]<floor:bound(b,low,np.array([0,0,1]),floor-low[2],24)
  if contact is None:continue
  if geomf(g,h) in [base[tips[f]-1] for f in contact]:continue
  for og in [3+h]:
   dist=mj.mj_geomDistance(m,a,og,g,.006,ft)*1e3
   if dist<4 and abs(dist)>1.e-6:
    bound(b,ft[3:]*1000,(ft[3:]-ft[:3])*1000/dist,4-dist,12)
 for c in a.contact:
  i,j=m.geom_bodyid[c.geom]
  if min(i,j)>=3+h*34 and max(i,j)<37+h*34 and c.dist<0:
   bound(j,c.pos*1000,c.frame[:3],-c.dist*1000,15,i,c.pos*1000)
 if contact:
  for f,(goal,w) in contact.items():
   s=np.sign(goal[1])
   pts=sidepoints(h,f)
   pt=pts[(s*pts[:,1]).argmin()]
   b=base[tips[f]-1]+h*34
   bound(b,pt,np.array([0,1,0]),goal[1]-s*8-pt[1],w*4)
   

def solve(h,j,u=None,n=30,prev=None,contact=None,floor=-1000,avoid=False,reg=1,anchor=None):
 if u is None:u=init(h,j)
 prior=init(h,j)
 wt=np.ones(21)
 wt[tips]=2.5
 for k in range(n):
  pos=fk(h,u)
  J=jac(h,pos,base+34*h)
  A=[(J*wt[:,None,None]).reshape(-1,28)]
  b=[((j-pos)*wt[:,None]).ravel()]
  def add(M,r,w):
   A.append(np.atleast_2d(M)*w)
   b.append(np.atleast_1d(r)*w)
  if contact:
   for f,(goal,w) in contact.items():
    i=tips[f]
    add(J[i],goal-pos[i],w)
  if anchor:anchor(h,u,add)
  if avoid:
   constrain(h,add,floor,contact)
  add(np.diag([0]*6+[8]*22),delta(u,prior)*np.r_[np.zeros(6),np.full(22,8)],1)
  if prev is not None:
   weights=np.array([.7]*3+[65]*3+[16]*22)
   add(np.diag(weights),delta(u,prev)*weights,reg)
  damp=np.array([.35]*3+[22]*3+[8]*22)
  M=np.vstack(A)
  v=np.hstack(b)
  H=M.T@M+np.diag(damp**2)
  g=M.T@v
  dx=np.linalg.solve(H,g)
  for it in range(5):
   clipped=np.clip(u[7:]+dx[6:],lo,hi)-u[7:]
   active=np.flatnonzero(abs(clipped-dx[6:])>1.e-6)+6
   if not len(active):break
   H[active]=np.eye(28)[active]
   g[active]=clipped[active-6]
   dx=np.linalg.solve(H,g)
  u=step(u,dx*min(.52,.22/max(abs(dx[3:]))))
 return u

def local(h,i):
 return (hands[h,i]-p[i])@Rot.from_euler("z",ori[i,2],degrees=True).as_matrix()
def inspect(h,i,u,j):
 pos=fk(h,u)
 e=norm(pos-j,axis=1)
 print(h,i,'error',np.round([e.mean(),e[tips].mean()],2),'rot',Rot.from_matrix(mat(u[3:7])).as_euler("xyz",degrees=True).round(1))
 print(pos[[0,5,9,13,17,3,4,7,8,11,12,15,16,19,20]].round().astype(int).T)
 print(u[7:].round(2))
if __name__=='__main__':
 for h in range(2):
  for i in [35,55,80,115]:
   j=local(h,i)
   u=solve(h,j)
   inspect(h,i,u,j)
