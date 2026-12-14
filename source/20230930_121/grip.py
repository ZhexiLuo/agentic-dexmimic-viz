import numpy as np,os,h2r_io,mujoco as mj
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import minimize
task=h2r_io.load_task(os.environ['T'])
demo=task.demo
p,q=demo.part_pose("tool")
r=Rot.from_quat(q,scalar_first=True)
h=demo.hands['right'].joints_m[:,[0,13,14,15,16,1,2,3,17,4,5,6,18,10,11,12,19,7,8,9,20]]
m=mj.MjModel.from_xml_path(os.environ['T']+'/scene.xml')
d=mj.MjData(m)
d.qpos[14:17]=[-1,-1,1]
ids=[37,40,42,43,45,47,48,49,51,53,54,55,57,59,60,61,63,66,67,68,70]
tips=np.arange(4,21,4)
fingers=['thumb','index','middle','ring','pinky']
def quat(rot):return rot.as_quat(scalar_first=True)
def rot(q):return Rot.from_quat(q,scalar_first=True)
def fk(x):
 d.qpos[-29:]=x
 mj.mj_kinematics(m,d)
 mj.mj_comPos(m,d)
 mj.mj_camlight(m,d)
 mj.mj_fwdPosition(m,d)
 return d.xpos[ids]
def cons(detail=False):
 for c in d.contact:
  b1,b2=m.geom_bodyid[c.geom]
  if max(b1,b2)<37: continue
  if detail: print(*(m.geom(i).name for i in c.geom),round(c.dist*1000,2),(1000*(c.pos-p[0])).round(1), c.frame[:3].round(2))
  yield c,b1,b2
def grasp_ref(i):
 return (r[0]*r[i].inv()).apply(h[i]-p[i])+p[0]
ref=np.mean([grasp_ref(i) for i in range(35,140)],axis=0)
seed=np.r_[p[0]+[.015,-.127,.014],quat(Rot.from_matrix([[0,0,1],[1,0,0],[0,1,0]])*Rot.from_euler("y",67,degrees=True)),[1.5,.05,.4,.0,.25],np.tile([.6,0,.85,.4],3),[.1,.7,0,.8,.45]]
jp=np.zeros((3,m.nv))
def jac(b,pt):
 mj.mj_jac(m,d,jp,None,pt,b)
 return jp[:,-28:].copy()
def optimize(seed,ref,w=None,goals=None,margin=.004,reg=0.004,steps=200,table=.002,debug=False,open_gap=.001):
 if w is None:w=np.ones(21);w[tips]=3
 if goals is None:goals={}
 m.geom_margin[m.geom_bodyid>=37]=margin
 def pose(z):return np.r_[seed[:3]+z[:3]*.1,quat(rot(seed[3:7])*Rot.from_rotvec(z[3:6])),z[6:]]
 def fun(z):
  x=pose(z)
  pts=fk(x)
  err=pts-ref
  val=np.einsum('ij,i,ij->',err,w,err)
  grad=sum((a*b)@jac(k,pt) for a,b,k,pt in zip(w,err,ids,pts))
  nearest={}
  for c,b1,b2 in cons():
   if b1>=37 and b2>=37: gap=.00015
   elif min(b1,b2)==0:gap=table
   else:
    key=m.body(max(b1,b2)).name.split('_')[1]
    gap=open_gap
    if key in goals:
     gap=goals[key]
     if key not in nearest or nearest[key][0]>c.dist:nearest[key]=(c.dist,c,b1,b2)
   if c.dist>=gap:continue
   loss,delta=pen(c,b1,b2,gap,160)
   val+=loss
   grad+=delta
  for k,(_,c,b1,b2) in nearest.items():
   loss,delta=pen(c,b1,b2,goals[k],80)
   val+=loss
   grad+=delta
  diff=z[6:]-seed[7:]
  val+=reg**2*diff@diff
  grad[6:]+=reg**2*diff
  grad[:3]*=.1
  v=z[3:6];angle=np.linalg.norm(v)
  if angle>1e-6:
   axis=v/angle
   g=grad[3:6].copy()
   grad[3:6]=g*np.sinc(angle/np.pi)+(1-np.sinc(angle/np.pi))*axis*(axis@g)+(1-np.cos(angle))/angle*np.cross(axis,g)
  return val*1e5,grad*2e5
 def pen(c,b1,b2,gap,w):
  e=c.dist-gap
  j=jac(b2,c.pos)-jac(b1,c.pos)
  return w*e**2,w*e*(c.frame[:3]@j)
 res=minimize(fun,np.r_[np.zeros(6),seed[7:]],jac=True,method="L-BFGS-B",bounds=[(None,None)]*6+list(m.jnt_range[-22:]),options=dict(maxiter=steps,maxcor=30))
 x=pose(res.x)
 if debug:
  print(res.fun,res.message,res.nit,x.round(4))
  show(x,ref)
 m.geom_margin[:]=0
 return x
def show(x,ref):
 pts=fk(x)
 errors=np.linalg.norm(pts-ref,axis=1)*1000
 print(np.c_[(pts-p[0])*1000,(ref-p[0])*1000,errors].round().astype(int))
 print(errors.mean(),errors[tips].mean())
 list(cons(True))
if __name__=="__main__":
 show(seed,ref)
 x=optimize(seed,ref,steps=400,debug=True)
 x=optimize(x,ref,goals=dict.fromkeys(fingers[:4],0),margin=.008,debug=True,steps=500)
 np.save('grip.npy',x)
