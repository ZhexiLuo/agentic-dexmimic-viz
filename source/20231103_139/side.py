from fit import *
from sim import *
rest=np.load("settle.npy")
po,ro=rest[:3],rot(rest[3:7])
def clash(A,B,it):
 for c in d.contact:
  a,b=c.geom
  if a<107 or b<107:continue
  ja=np.empty((3,m.nv))
  jb=ja.copy()
  mj.mj_jac(m,d,ja,None,c.pos,m.geom_bodyid[a])
  mj.mj_jac(m,d,jb,None,c.pos,m.geom_bodyid[b])
  J=(c.frame[:3]@(jb-ja))[-28:]*10
  A.append(J[None]*5)
  B.append(np.array([(.1-1000*c.dist)*5]))
def target(tx=-2,ix=13):
 goal[fingers]=[[tx,20,-11],[ix,-21,-13],[ix-20,-23,-14],[ix-41,-26,-13],[ix-64,-27,-11]]
 goal[[3,7,11,15,19]]=[[tx-19,27,6],[ix+9,-30,11],[ix-8,-37,5],[ix-34,-44,5],[ix-56,-45,3]]
 W[fingers]=[6,6,4,3,3]
 W[fingers-1]=1.3
def setup(x,tx=-2,ix=13,reg=6,clear=.2):
 d.qpos[:14]=rest
 target(tx,ix)
 def se(A,B,it):
  avoid(A,B,it,clear,16)
  clash(A,B,it)
 def go(z,cb,n):return solve(z,ro.apply(goal*.001)+po,W,reg,n,cb,world(x0,po,ro))
 z=go(x,None,18)
 z=go(z,se,35)
 return z
def describe(z):
 print('pose',inv(z,po,ro).round(3))
 print('kp',local(fk(z),po,ro).round().astype(int).tolist())
 mj.mj_forward(m,d)
 for i in handgeom:
  for j in [table]+list(range(3,18)):
   vec=np.empty(6)
   dist=mj.mj_geomDistance(m,d,j,i,.002,vec)
   if dist<.002:print(i,j,round(dist*1e3,2),local(vec[:3],po,ro).round(1),ro.inv().apply((vec[3:]-vec[:3])/dist).round(2))
 print('self',[(c.geom.tolist(),round(c.dist*1000,1)) for c in d.contact if min(c.geom)>=107])
def grip(z,forces):
 fk(z)
 dz=np.zeros(22)
 for j,f in enumerate(forces):
  b=bodies[fingers[j]]
  jac=np.empty((3,m.nv))
  v=d.xpos[b]*.78+d.xpos[bodies[fingers[j]-1]]*.22
  mj.mj_jac(m,d,jac,None,v,b)
  dz+=ro.apply(f)@jac[:,-22:]
 return dz/m.actuator_gainprm[-22:,0]
def traject(z,start=24,end=62):
 fs=np.arange(start*10,end*10+1)/10
 g=inv(z,po,ro)
 xs=np.array([world(g,p[i],r[i]) for i in range(132)])
 xs[:31]=z
 xs[31:,2]+=.004
 xs=interp(np.arange(132),xs,fs,13)
 return fs,xs
def test(z,f=9,pr=2):
 fs,xs=traject(z)
 u=feed(xs)
 force=grip(z,[[0,-f,0],[0,.65*f,1.5],[0,.35*f,0],[0,0,0],[0,0,0]])
 print('grip',force.round(3))
 u[:,7:]+=force*np.clip((fs-25)/4,0,1)[:,None]
 reset(xs[0])
 d.qpos[:14]=rest
 for j,x in enumerate(xs):
  if j%(10*pr)==0:metrics(round(fs[j]),x)
  step(u[j])
if __name__=='__main__':
 z=setup(world(x0,po,ro))
 np.save('side',z)
 describe(z)
 test(z)
