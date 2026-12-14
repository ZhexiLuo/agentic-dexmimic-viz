from lift import *
def adapt(p,goal=H,offset=np.array([-39,7,-3]),ang=np.array([.1,.37,-.08]),mask=np.ones(5),n=6):
 a=p.copy()
 fk(a)
 pad=local(d.geom_xpos[pads])
 d.qpos[2]+=0.3
 d.qpos[9]-=.5
 a[2]+=.3
 offset=offset.copy()
 ang=ang.copy()
 for i in range(n):
  g=Rot.from_rotvec(ang).inv().apply(goal-offset)
  wt=np.array([.5]+[.6,1,1,1.6]*5)
  shift=U.T@[0,0,300]
  a=solve(a,g+shift,pad+shift,gap=.04,weight=mask*30,reg=.07,n=20,collision=30,pt=wt)
  fk(a)
  y=local(d.xpos[ids])-shift
  def fun(z):
   b=Rot.from_rotvec(z[:3]/100).apply(y)+z[3:]
   s=np.linalg.norm(b-goal,axis=1)
   return (s.mean()/40)**4+(s[T].mean()/30)**4+sum((np.linalg.norm(v)/w)**20*.4 for v,w in [(z[:3],43),(z[3:],42)])
  z=minimize(fun,np.r_[ang*100,offset]).x
  offset=z[3:]
  ang=z[:3]/100
 b=Rot.from_rotvec(ang).apply(y)+offset
 s=np.linalg.norm(b-goal,axis=1)
 print('score',s.mean().round(1),s[T].mean().round(1),z.round(1),'pads',(local(d.geom_xpos[pads])-pad-shift).round().astype(int).tolist())
 d.qpos[:14]=m.qpos0[:14]
 a[2]-=.3
 return a,ang,offset
def check(a,ang,offset,indices):
 fk(a)
 y=local(d.xpos[ids])
 for i in indices:
  rotw=loc[i].inv()
  R=rotw*Rot.from_rotvec(ang)
  d.qpos[:7]=pose(x[i]+.001*rotw.apply(offset),R*base.inv()*r[0],[])
  d.qpos[-29:]=pose(d.qpos[:3]+.001*R.apply(y[0]),R*base.inv()*rot(a),a[7:])
  mj.mj_fwdPosition(m,d)
  err=np.linalg.norm(d.xpos[ids]-ref[i],axis=1)*1000
  print(i,err.mean().round(1),err[T].mean().round(1),min([0]+[round(c.dist*1e3,1) for c in d.contact if max(c.geom)>1 and (min(c.geom)<2 or 27<=max(c.geom)<52 and min(c.geom)<27)]))
 d.qpos[:14]=m.qpos0[:14]
if __name__=='__main__':
 for j in [1,0,2]:
  for ma in [[1,1,1,1,1],[1,1,1,.2,0],[1,1,1,0,0]]:
   p=np.load('pinch%d.npy'%j)
   a,b,c=adapt(p,mask=np.array(ma))
   np.savez('air%d%d'%(j,sum(np.array(ma)>0)),p=a,b=b,c=c)
   if ma[-2]==.2:
    detail(a,True)
    check(a,b,c,[25,30,35,41,50,65,90,110,120,125,130,135])
   print('angles',(a[7:]-p[7:]).round(2))
