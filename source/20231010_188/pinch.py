from ik import *
from scipy.optimize import lsq_linear
def solve(p,goal,pad=None,gap=1,weight=2,reg=.08,n=40,prior=None,fix=0,collision=12,pt=None,con=None):
 if prior is None: prior=p
 if pt is None:pt=np.array([.7]+[.8,.8,.8,1.5]*5)
 old=m.geom_margin.copy()
 m.geom_margin[segments]=max(gap+1,2)*.001
 bound=np.r_[[12]*3,[.16]*25]
 mat=np.diag(np.r_[[.6]*3,[50]*3,[22]*22])
 scale=np.r_[[.001]*3,[1]*25]
 delta=np.zeros(m.nv)
 j=np.empty((3,m.nv))
 def J(body,y):
  mj.mj_jac(m,d,j,None,y,body)
  return U.T@j[:,-28:]*(scale*1000)
 d.qpos[-29:]=p
 for k in range(n):
  mj.mj_fwdPosition(m,d)
  p=d.qpos[-29:]
  rows=[(pt[i]*J(b,d.xpos[b])) for i,b in enumerate(ids)]
  errs=[(pt[:,None]*(goal-local(d.xpos[ids]))).ravel()]
  if pad is not None:
   for i,g in enumerate(pads):
    w=weight if np.isscalar(weight) else weight[i]
    rows.append(w*J(m.geom_bodyid[g],d.geom_xpos[g]))
    errs.append(w*(pad[i]-local(d.geom_xpos[g])))
  if con is not None:
   for i,g,a,w in con:
    rows.append(w*J(m.geom_bodyid[g],d.geom_xpos[g]))
    errs.append(w*(a-local(d.geom_xpos[g])))
  for c in d.contact:
   a,b=c.geom
   if max(a,b)<107:continue
   margin=gap if min(a,b)<107 else .5
   if c.dist*1000>margin+.4:continue
   w=collision if min(a,b)<107 else 6
   rows.append(w*c.frame[:3]@U@(J(m.geom_bodyid[b],c.pos)-J(m.geom_bodyid[a],c.pos)))
   errs.append([w*(margin-c.dist*1000)])
  dp=np.r_[(prior[:3]-p[:3])*1e3,(rot(p).inv()*rot(prior)).as_rotvec(),prior[7:]-p[7:]]
  rows.extend([reg*mat,.25*mat])
  errs.extend([reg*mat@dp,np.zeros(28)])
  limits=(np.maximum(-bound,np.r_[-bound[:6],lo-p[7:]]),np.minimum(bound,np.r_[bound[:6],hi-p[7:]]))
  if fix:
   rows.append(np.eye(28)[:6]*np.array([1]*3+[100]*3)[:,None]*fix)
   errs.append(np.zeros(6))
  sol=lsq_linear(np.vstack(rows),np.concatenate(errs),bounds=limits,method='bvls').x
  delta[-28:]=scale*sol
  mj.mj_integratePos(m,d.qpos,delta,.65)
 m.geom_margin[:]=old
 return d.qpos[-29:].copy()
def init(i=16):
 G=local(ref[i])
 forward=G[9]-G[0]
 across=G[5]-G[17]
 normal=np.cross(across,forward)
 across=np.cross(forward,normal)
 axes=np.column_stack([normal,across,forward])
 fingers=[1.1,0,.4,0,.4]+[.55,0,.6,.3]*3+[0,.65,0,.8,.4]
 return pose(ref[i,0]+[0,0,.06],base*Rot.from_matrix(axes/np.linalg.norm(axes,axis=0)),fingers)
def test(p,verbose=False):
 detail(p,verbose)
 a=local(d.xpos[ids])
 def err(z):
  b=Rot.from_rotvec(z[:3]/100).apply(a)+z[3:]
  s=np.linalg.norm(b-H,axis=1)
  return (s.mean()/40)**3+(s[T].mean()/30)**3+sum((np.linalg.norm(q)/v)**12 for q,v in [(z[:3],45),(z[3:],41)])
 z=minimize(err,np.zeros(6),method='BFGS').x
 err=np.linalg.norm(Rot.from_rotvec(z[:3]/100).apply(a)+z[3:]-H,axis=1)
 print('adapt',z.round(),err.mean().round(1),err[T].mean().round(1))
g1=local(ref[17])
pa=np.array([[0,-4,-3],[50,3,-4],[49,-15,-5],[49,-34,-5],[55,-55,-6]])
if __name__=='__main__':
 p=solve(init(),g1,gap=6)
 test(p,True)
 for i,pp in enumerate([pa,pa+[[1,-17,0]]+np.array([[0,0,0]]+[[0,17,0]]*4),pa+np.array([[-10,13,0]]+[[0,0,0]]*4)]):
  a=p.copy()
  for ht in [41,27,16,7,0]:
   a=solve(a,g1,pp+[0,0,ht],weight=[14,7,7,7,5],gap=.2,n=22,collision=40)
  test(a,True)
  np.save('pinch%d'%i,a)
