from grasp import *
from scipy.optimize import lsq_linear
def jacrot(x):
 v=x[3:6]
 a=np.linalg.norm(v)
 i,j,k=v
 s=np.array([[0,-k,j],[k,0,-i],[-j,i,0]])
 return np.eye(3)-(1-np.cos(a))/a**2*s+(a-np.sin(a))/a**3*(s@s)
def jac(b,y):
 j=np.zeros((3,m.nv))
 mj.mj_jac(m,d,j,None,y,b)
 return j[:,-28:]
def transform(x):
 a=np.eye(28)
 a[:3,:3]=r[0].as_matrix()
 a[3:6,3:6]=jacrot(x)
 return a
pads=[[115,117],[125,127],[135,137],[145,147],[157,159]]
def solve(x,goal=ref,wt=2.5,attract=True,reg=.004,margin=.0002,nfev=65):
 weights=np.ones((21,1))
 weights[tips]=wt
 m.geom_margin[gm]=.014 if attract else .004
 nominal=x.copy()
 def fun(z):
  points=fk(z)
  a=transform(z)
  jpts=(np.array([r[0].as_matrix().T@jac(i,d.xpos[i]) for i in ids])@a)
  res=[((points-goal)*weights).ravel(),reg*(z[6:]-nominal[6:])]
  jacob=[(jpts*weights[:,:,None]).reshape(-1,28),np.eye(28)[6:]*reg]
  contacts={}
  for c in d.contact:
   i,j=sorted(c.geom)
   if j<107:continue
   key=(0 if i<3 else 1 if i<27 else 2 if i<52 else 3,j)
   if key not in contacts or contacts[key].dist>c.dist:contacts[key]=c
  def grad(c):
   b1,b2=m.geom_bodyid[c.geom]
   j=jac(b2,c.pos)-jac(b1,c.pos)
   return c.frame[:3]@j@a
  dist=np.zeros(m.ngeom)
  J=np.zeros((m.ngeom,28))
  for (g,i),c in contacts.items():
   threshold=.002 if g==0 else margin if g==1 else 0
   if c.dist<threshold and c.dist-threshold<dist[i]:
    dist[i]=c.dist-threshold
    J[i]=grad(c)
  res.append(dist[gm]*18)
  jacob.append(J[gm]*18)
  if attract:
   for gi in pads:
    options=[contacts[1,j] for j in gi if (1,j) in contacts]
    c=min(options,key=lambda c:c.dist)
    res.append([10*(c.dist-margin)])
    jacob.append(10*grad(c))
  fun.J=np.vstack(jacob)
  return np.concatenate(res)
 sol=least_squares(fun,x,jac=lambda z:fun.J,bounds=bounds,max_nfev=nfev)
 m.geom_margin[gm]=0
 return sol.x
def wrench(x,verbose=True,grip=12.):
 m.geom_margin[gm]=.003
 fk(x)
 contacts={}
 for c in d.contact:
  i,j=sorted(c.geom)
  if i not in tool or j<107:continue
  if j not in contacts or c.dist<contacts[j].dist:contacts[j]=c
 cols=[]
 tau=[]
 for pad in pads:
  c=min([contacts[i] for i in pad if i in contacts],key=lambda a:a.dist)
  j=max(c.geom)
  normal=c.frame[:3]*(1 if c.geom1==j else -1)
  f=c.frame.reshape(3,3)*np.sign(c.frame[:3]@normal)
  pos=c.pos-p[0]
  if verbose: print(j,round(c.dist*1000,2),np.round(r[0].inv().apply(pos)*1000,2),r[0].inv().apply(normal).round(2))
  cols.extend(np.c_[f, np.cross(pos,f)*20])
  tau.extend(f@jac(m.geom_bodyid[j],c.pos)[:,6:])
 m.geom_margin[gm]=0
 target=np.zeros(15)
 target[::3]=[grip,grip*.25,grip*.25,grip*.25,grip*.25]
 lower=np.full(15,-np.inf)
 lower[::3]=target[::3]*.65
 mat=np.array(cols).T
 sol=lsq_linear(np.vstack([mat,.02*np.eye(15)]),np.r_[np.zeros(6),.02*target],bounds=(lower,np.inf))
 tq=sol.x@np.array(tau)
 kp=m.actuator_gainprm[-22:,0]
 u=x[6:]+tq/kp
 if verbose: print('forces',sol.x.reshape(-1,3),'net',mat@sol.x,'tq',tq,'target',u,'sat',(u-np.clip(u,lo,hi))*kp)
 return np.clip(u,lo,hi)
if __name__=='__main__':
 x=np.load('fit.npy')
 z=solve(x)
 info(z)
 u=wrench(z)
 np.savez('grasp.npz',x=z,u=u)
