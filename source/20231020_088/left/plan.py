from ik import *
import sys

ts=np.arange(1081)/10
t=np.arange(109)
def gauss(a,sigma):return gaussian_filter1d(a,sigma,axis=0,mode='nearest')
def interp(a):return CubicSpline(t,a)(ts)
def blend(t1,t2,t=t):
 s=np.clip((t-t1)/(t2-t1),0,1)
 return (s*s*(3-2*s))[:,None]
def approach(xg,n=22,verbose=False):
 X=np.tile(xg,(109,1))
 for seq in (range(31,-1,-1),range(103,109)):
  x=xg.copy()
  for i in seq:
   if i<9:
    X[i]=X[9]
    continue
   goal=ref0[i].copy() if i>31 else ref[i].copy()
   goal[:,2]+=np.clip((.79-goal[:,2])*.55,0,.018)
   reg=.045 if i in (31,103) else .022
   weights=np.ones((21,1))
   weights[4::4]=2.6
   x=solve(x,goal,{},coll=6.,regular=reg,weights=weights,n=n)
   X[i]=x
   if verbose:
    h=pose(x)
    print(i,np.round(np.linalg.norm(h-goal,axis=1)[4::4]*1000,2),round(np.linalg.norm(h-goal,axis=1).mean()*1000,2),x[:3].round(3),x[3:6].round(3),np.round(x[6:11],2),round(min([c.dist for c in d.contact if max(c.geom1,c.geom2)>=52]+[0])*1000,1))
 return X
def plan(X,grip=None,small=.7,rot=None,z=None,offset=None,smooth=6.,lead=0):
 if grip is None:grip=np.r_[.08,0.,.12,0.,.15,.15,0.,.32,.1,.10,0.,.23,0.,.10,.0,.1,.25,.06,.09,.0,.09,.12]
 if z is None:z=np.zeros(109)
 if rot is None:rot=np.zeros((109,3))
 if offset is None:offset=np.zeros((109,3))
 Q=gauss(interp(X),smooth)
 A=blend(34,48)*blend(100,85)
 D=delta.as_rotvec()
 D[:36]=0
 D[36:44,2]*=blend(36,44)[36:44,0]
 D=D*small+rot
 P=p.copy()
 P[:36]=p[0]
 P[:,2]+=z
 P+=offset
 dd=R.from_rotvec(gauss(interp(D),10))
 Q[:,:3]=dd.apply(Q[:,:3]-p[0])+gauss(interp(P),10)
 qr=dd*R.from_rotvec(Q[:,3:6])
 q=np.c_[Q[:,:3],qr.as_quat()[:,[3,0,1,2]],Q[:,6:].clip(*bounds.T)]
 vel=np.gradient(q[:,7:],axis=0)*300
 acc=np.gradient(vel,axis=0)*300
 u=q[:,7:]+(-m.actuator_biasprm[:22,2]*vel+m.dof_armature[18:40]*acc+m.dof_frictionloss[18:40]*np.tanh(vel/.4))/m.actuator_gainprm[:22,0]
 u+=grip*blend(28,34,ts)*blend(104,101,ts)
 u=gauss(u,2.).clip(*bounds.T)
 return q,u
def save(name,q,u):
 np.savez(name,q=q,u=u)
if __name__=='__main__':
 a=sys.argv[1]
 x=np.load(f'g{a}.npy')
 X=approach(x,verbose=True)
 np.save(f'X{a}',X)
 q,u=plan(X)
 save('left',q,u)
