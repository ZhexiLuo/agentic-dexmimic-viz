from left import *
from scipy.optimize import minimize
def setup(x):
 setpose(x)
 mj.mj_comPos(m,d)
 mj.mj_camlight(m,d)
 mj.mj_fwdPosition(m,d)

def jpos(pos,b):
 J=np.zeros((3,m.nv))
 mj.mj_jac(m,d,J,None,pos,int(b))
 return J[:,12:40]

def dist(a,b,cut=.02):
 v=np.empty(6)
 ds=mj.mj_geomDistance(m,d,int(a),int(b),cut,v)
 return ds,v

def dd(a,b,cut=.02):
 ds,v=dist(a,b,cut)
 if ds>=cut:return ds,np.zeros(28)
 n=(v[3:]-v[:3])/ds
 return ds, n@(jpos(v[3:],m.geom_bodyid[b])-jpos(v[:3],m.geom_bodyid[a]))

def opt(g,x,targets=None,margin=.0008,wtips=2.,regularization=.006,it=45):
 q0=x.copy()
 weight=np.ones(21)
 weight[tips]=wtips
 lo,hi=np.r_[np.full(6,-np.inf),L],np.r_[np.full(6,np.inf),U]
 reg=np.r_[[.25]*3,regularization*np.ones(25)]
 def build(x,penalty):
  setup(x)
  r=[((d.xpos[ids]-g)*weight[:,None]).ravel(),(x-q0)*reg]
  A=[np.vstack([jpos(d.xpos[bi],bi)*wi for bi,wi in zip(ids,weight)]),np.diag(reg)]
  if targets:
   for geom,point in targets.items():
    b=m.geom_bodyid[geom]
    point=np.array(point)/1000+p[0]
    v=np.empty(6)
    ds=mj.mj_geomDistance(m,d,geom,29 if point[2]>p[0,2]+.005 else 28,.05,v)
    r.append((d.geom_xpos[geom]-point)*5)
    A.append(jpos(d.geom_xpos[geom],b)*5)
    ds,J=dd(geom,29 if point[2]>p[0,2]+.005 else 28,.05)
    r.append(np.atleast_1d(ds*penalty))
    A.append(J[None]*penalty)
  seen=set()
  for c in d.contact:
   a,b=c.geom
   if max(a,b)<52 or min(a,b)>105:continue
   if tuple(c.geom) in seen:continue
   seen.add(tuple(c.geom))
   if min(a,b)<52 and max(a,b) in (targets or {}) and min(a,b) in [28,29]:continue
   if c.dist>=margin:continue
   n=c.frame[:3]
   J=n@(jpos(c.pos,m.geom_bodyid[b])-jpos(c.pos,m.geom_bodyid[a]))
   r.append(np.atleast_1d((c.dist-margin)*penalty))
   A.append(J[None]*penalty)
  if targets:
   idx=[89,91,93,103,105]
   for j,y in zip(idx,[-82,-89,-92,-105,-105]):
    r.append(np.atleast_1d(max(0,d.geom_xpos[j,1]-p[0,1]-y/1000)*2))
    A.append(jpos(d.geom_xpos[j],m.geom_bodyid[j])[1:2]*2)
  return np.concatenate(r),np.vstack(A)
 old=m.geom_margin.copy()
 m.geom_margin[:]=.002
 x=x.copy()
 for i in range(it):
  r,A=build(x,min(40,4+1.3*i))
  diag=np.r_[[.1]*3,[.013]*25]
  H=A.T@A+np.diag(diag**2)
  c=A.T@r
  dx=np.linalg.solve(H,-c)
  fixed=np.zeros(len(x),bool)
  for _ in range(14):
   viol=((x+dx<lo)|(x+dx>hi))&~fixed
   if not any(viol):break
   fixed|=viol
   dx[fixed]=np.clip(x+dx,lo,hi)[fixed]-x[fixed]
   dx[~fixed]=np.linalg.solve(H[~fixed][:,~fixed],-c[~fixed]-H[~fixed][:,fixed]@dx[fixed])
  fac=min(.75,.18/np.max(np.abs(dx)),.012/np.max(np.abs(dx[:3])))
  x[:3]+=fac*dx[:3]
  x[3:6]=(Rot.from_rotvec(x[3:6])*Rot.from_rotvec(fac*dx[3:6])).as_rotvec()
  x[6:]=np.clip(x[6:]+fac*dx[6:],L,U)
 m.geom_margin[:]=old
 return x

def dbg(x,g):
 a=setpose(x)
 print(x)
 print(((a-p[0])*1000).round().astype(int).T)
 print(np.linalg.norm(a-g,axis=-1)[tips]*1000)
 setup(x)
 print('contacts',[(tuple(c.geom),round(c.dist*1000,2)) for c in d.contact if max(c.geom)>=52][:12])
 for j in [61,63,71,73,81,83,91,93]:
  ds,g1,v=min((dist(j,i)[0],i,dist(j,i)[1]) for i in [28,29,30])
  print(j,g1,round(ds*1000,2),np.round((v[:3]-p[0])*1000,1),np.round((v[3:]-v[:3])/ds,2))

def pinch():
 g=grip+p[0]
 g[tips[:3]]=p[0]+np.array([[12,-56,4],[-12,-56,14],[-12,-56,-8]])/1000
 x=fit(g)
 targets={63:[5,-56,4],73:[-6,-55,15],83:[-6,-55,-8]}
 x=opt(g,x,targets,it=85)
 return x,targets
if __name__=='__main__':
 x,t=pinch()
 dbg(x,grip+p[0])
 np.save('pinch.npy',x)

