from geo import *

bounds=m.jnt_range[3:25]
lo=np.r_[[-np.inf]*6,bounds[:,0]]
hi=np.r_[[np.inf]*6,bounds[:,1]]
def skew(x):
 a,b,c=x
 return np.array([[0,-c,b],[c,0,-a],[-b,a,0]])
def right_jac(rv):
 a=np.linalg.norm(rv)+1e-12
 A=skew(rv)
 return np.eye(3)-(1-np.cos(a))/a**2*A+(a-np.sin(a))/a**3*A@A
def solve(x,goal,contact={},coll=4.,regular=.002,weights=None,x0=None,n=100,handle=True,shift=0.0):
 if weights is None:
  weights=np.ones((21,1))
  weights[4::4]=3
 scale=np.r_[[15.]*3,[1.]*3,[.5]*22]
 if x0 is None:x0=x.copy()
 last=None
 def fun(x,jac=False):
  nonlocal last
  if jac:return last
  h=pose(x)
  out=np.zeros((63+28+len(contact)+128,29))
  out[:63,-1]=(h-goal).ravel()
  js=np.empty((3,68))
  for i,id in enumerate(ids):
   mj.mj_jacBody(m,d,js,None,id)
   out[i*3:i*3+3,:28]=js[:,12:40]
  out[:63]*=np.broadcast_to(weights,h.shape).reshape(-1,1)
  def distance(j,g1,g2,dist,a,b,normal,weight):
   out[j,-1]=dist*weight
   if g1>=52:
    mj.mj_jac(m,d,js,None,a,m.geom_bodyid[g1])
    out[j,:28]-=(normal*weight)@js[:,12:40]
   if g2>=52:
    mj.mj_jac(m,d,js,None,b,m.geom_bodyid[g2])
    out[j,:28]+=(normal*weight)@js[:,12:40]
  j=63
  out[j:j+28,:28]=np.diag(scale*regular)
  out[j:j+28,-1]=(x-x0)*scale*regular
  j+=28
  for gi,weight in contact.items():
   gs=gi if isinstance(gi,tuple) else [gi]
   p=np.zeros(6)
   best=3
   for g in gs:
    dd=mj.mj_geomDistance(m,d,28,g,.3,p)
    if dd<best:best=dd;line=p.copy();gg=g
   norm=(line[3:]-line[:3])/(best+1e-12)
   distance(j,28,gg,best+shift,line[:3],line[3:],norm,weight)
   j+=1
  done=set()
  for c in d.contact:
   g1,g2=c.geom
   if max(g1,g2)<52 or min(g1,g2)==28 and not handle:continue
   if (g1,g2) in done:continue
   done.add((g1,g2))
   distance(j,g1,g2,c.dist,c.pos,c.pos,c.frame[:3],coll)
   j+=1
  out[:,3:6]=out[:,3:6]@right_jac(x[3:6])
  last=out[:,:28].copy()
  return out[:,-1].copy()
 res=least_squares(fun,x.clip(lo+1e-8,hi-1e-8),jac=lambda x:fun(x,True),bounds=(lo,hi),max_nfev=n,x_scale=1/scale,ftol=1e-6,gtol=1e-7)
 return res.x
def find(a=35,tilt=25,s=.034,z=.078,y=-.004,verbose=False):
 x=grasp(s,z,a,y,[1.2,0,.6,0,.35,.72,0,1.25,.9])
 rot=R.from_rotvec(x[3:6])
 rot2=R.from_rotvec(ex*tilt*np.pi/180)*rot
 x[:3]=ctr+rot2.apply(rot.inv().apply(x[:3]-ctr))
 x[3:6]=rot2.as_rotvec()
 contact={53:7,95:7,(56,59,61):7,(65,67,69,71):8,(77,79,81):5,(87,89,91):5,(99,101,103):5}
 for coll in (2,9,24):
  x=solve(x,refg,contact,coll,regular=.009,n=45)
  if verbose:info(x)
 return x
if __name__=='__main__':
 for a,t in [(30,25),(10,40),(55,30),(0,40),(-10,55)]:
  x=find(a,t)
  np.save(f'g{a}',x)
  info(x)
  err=np.linalg.norm(pose(x)-ref0[31:104],axis=2)[:,4::4].mean(1)
  print('max',err.max()*1000,np.argmax(err)+31)
