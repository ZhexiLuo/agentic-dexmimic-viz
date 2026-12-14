from fit import *
def describe(x):
 a=fk(x)
 print(x.round(3))
 print((a-[0,0,400]).round().astype(int).T)
 seen=set()
 for c in contacts(1):
  pair=(m.geom(c.geom1).name,m.geom(c.geom2).name)
  if pair in seen: continue
  seen.add(pair)
  print(*pair,round(c.dist*1000,2),(c.pos*1000-[0,0,400]).round(),c.frame[:3].round(2))
def grab(xt=8,xi=6,xm=36,yt=-9,yi=6,ym=13,zt=10,zi=10,zm=11):
 setup()
 t=gr[33:78].mean(0)
 t[tips]=[[xt,yt,zt],[xi,yi,zi],[xm,ym,zm],[63,23,12],[83,35,15]]
 t[:,2]+=400
 w=np.ones(21)
 w[tips]=[9,9,7,3,3]
 x=solve(t,w=w,n=60)
 x=solve(t,x=x,w=w,pen=18,n=75)
 return x
def adjust(x,delta):
 a=fk(x)
 a[tips[:3]]+=delta
 w=np.ones(21)
 w[tips]=[7,7,7,3,3]
 return solve(a,x=x,w=w,reg=8,n=35)
def shift(x,off):
 y=x.copy()
 y[:3]+=off
 return y
def world(x,pos,R):
 y=x.copy()
 y[:3]=pos+R.apply(x[:3]-[0,0,400])
 y[3:6]=(R*rot(x)).as_rotvec()
 return y
def test(x,cl,op,verbose=True):
 d.qpos[:]=m.qpos0
 d.qpos[14:17]=[0,-1,1]
 d.qvel[:]=0
 R=Rot.from_euler('z',-35,degrees=True)
 origin=np.array([123,52,786])
 y=world(x,origin,R)
 fk(world(shift(op,[0,0,33]),origin,R))
 mj.mj_forward(m,d)
 for i in range(520):
  a=np.clip((i-65)/35,0,1)
  b=np.clip((i-125)/65,0,1)
  z=33*max(1-i/55,0)+72*(.5-.5*np.cos(np.pi*b))
  new=y[:3]+[0,0,z]
  d.qvel[40:43]=(new/1000-d.qpos[43:46])*300
  d.qpos[46:50]=quat(rot(y))
  d.qvel[43:46]=0
  d.ctrl[22:]=op[6:]*(1-a)+cl[6:]*a
  mj.mj_step(m,d)
  d.qpos[43:46]=new/1000
  err=R.inv().apply(d.qpos[:3]*1000-origin-[0,0,z])
  ang=(R.inv()*Rot.from_quat(d.qpos[3:7],scalar_first=True)).as_rotvec(degrees=True)
  if verbose and i in [55,85,110,130,160,200,300,500]:
   print(i,err.round(1),ang.round(1),set(m.geom(c.geom2).name for c in d.contact if m.geom_bodyid[c.geom1]==1 and m.geom_bodyid[c.geom2]>=37))
 return np.r_[err,ang]
if __name__=='__main__':
 for params in [(),(4,0,30),(10,13,38)]:
  x=grab(*params)
  describe(x)
  op=adjust(x,[[0,-17,3],[0,17,3],[0,13,3]])
  for k in [5,12,20]:
   cl=adjust(x,np.array([[0,1,0],[0,-.8,0],[0,-.6,0]])*k)
   print(k,test(x,cl,op,k==12))
