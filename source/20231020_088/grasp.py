from right import *
ids=np.array([38,40,42,43,45,47,48,49,51,53,54,55,57,59,60,61,63,66,67,68,70])
tips=np.arange(4,21,4)
lo,hi=m.jnt_range[-22:].T
bounds=(np.r_[np.full(6,-np.inf),lo],np.r_[np.full(6,np.inf),hi])
gm=np.where((m.geom_bodyid>=37)&(m.geom_contype+m.geom_conaffinity>0))[0]
tool=np.arange(3,27)
thumb=gm[(m.geom_bodyid[gm]>=39)&(m.geom_bodyid[gm]<=45)]
fingers=gm[m.geom_bodyid[gm]>=46]
ref=local[32:101].mean(0)
def qvec(x):
 return np.r_[x[:3],Rot.from_rotvec(x[3:6]).as_quat(scalar_first=True),x[6:]]
def unpack(q):
 return np.r_[q[:3],Rot.from_quat(q[3:7],scalar_first=True).as_rotvec(),q[7:]]
def world(x,idx=0):
 q=qvec(x)
 q[:3]=r[idx].apply(q[:3])+p[idx]
 q[3:7]=(r[idx]*Rot.from_rotvec(x[3:6])).as_quat(scalar_first=True)
 return q
def fk(x):
 d.qpos[:14]=m.qpos0[:14]
 d.qpos[-29:]=world(x)
 mj.mj_fwdPosition(m,d)
 return (d.xpos[ids]-p[0])@r[0].as_matrix()
def start(target):
 x=np.zeros(28)
 x[6:]=[1.05,0.1,0.5,0,0.5]+[0.7,0,0.6,0.4]*3+[0.1,0.7,0,0.6,0.4]
 a=fk(x)
 R,_=Rot.align_vectors(target-target.mean(0),a-a.mean(0))
 x[:3]=target.mean(0)-R.apply(a.mean(0))
 x[3:6]=R.as_rotvec()
 return x
def info(x):
 a=fk(x)
 print('x',x)
 print('points',np.c_[a*1000,np.linalg.norm(a[:,:2],axis=1)*1000].round(1))
 errs=np.linalg.norm(a-local,axis=-1)*1000
 for y in (errs.mean(1),errs[:,tips].mean(1)):
  print('err',y[30:103:3].round(1),'max',np.max(y[30:103]))
 print('contacts',[(int(c.geom1),int(c.geom2),round(float(c.dist)*1000,2)) for c in d.contact if max(c.geom)>=106])
def fit():
 x=start(ref)
 target=ref.copy()
 target[4]=[.058,-.042,.016]
 target[tips[1:]]=[[.087,-.014,-.025],[.066,-.033,-.036],[.048,-.054,-.034],[.019,-.084,-.028]]
 wt=np.ones((21,1))
 wt[tips]=2
 def cost(z):
  a=fk(z)
  return np.r_[((a-target)*wt).ravel(),.004*(z[6:]-x[6:])]
 z=least_squares(cost,x,bounds=bounds,max_nfev=30).x
 info(z)
 return z
if __name__=='__main__':
 print(gm,m.geom_contype[gm],m.geom_conaffinity[gm])
 z=fit()
 np.save('fit.npy',z)
