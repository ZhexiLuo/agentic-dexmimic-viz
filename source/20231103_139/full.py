from entry import *
from scipy.interpolate import PchipInterpolator as Pchip
def curve(samples,t=np.arange(132)):
 return Pchip(*zip(*samples))(np.clip(t,samples[0][0],samples[-1][0]))
def right(f=13,a=.6,tx=-15,ty=10,tz=-11,curl=2,rx=9,ry=-15,rz=-6,move=(0,0,0),start=26,sm=9,extra=None,change=None):
 fs=np.arange(1311)/10
 xs=np.tile(z,(132,1))
 seed={int(i):x for i,x in np.load('entry.npz').items()}
 op=spread(z)
 def shifted(x,delta):
  return np.r_[x[:3]+ro.apply(np.array(delta)*.001),x[3:]]
 pp=[(i,v) for i,v in seed.items() if i<=20]
 pp.extend([(22,shifted(op,[-4,-47,15])),(24,shifted(op,[0,-13,16])),(26,op),(28,z),(30,z)])
 points=np.arange(31)
 xs[:31]=interp(*zip(*pp),points)
 for i in range(31,108):
  delta=np.clip((i-31)/7,0,1)
  rt=r[i]*Rot.from_rotvec(np.array([rx,ry,rz])*np.pi/180*delta)
  t=p[i]+r[i].apply(np.array([tx,ty,tz])*.001)*delta+[0,0,.003]
  xs[i]=world(g,t,rt)
 xs[23:32,:3]+=ro.apply(np.array(move)*.001)
 if extra is not None:xs[:,:3]+=extra
 if change is not None:change(xs)
 rel=inv(op,po,ro)
 final=rot(xs[104,3:7])*rot(g[3:7]).inv()
 dest=xs[104,:3]-final.apply(g[:3])
 end=world(rel,dest,final)
 xt=[(103,xs[103]),(105,xs[105]),(107,shifted(end,[7,-2,7])),(109,shifted(end,[9,-10,14])),(111,shifted(end,[14,-25,17]))]+sorted((i,v) for i,v in seed.items() if i>=113)
 xs[104:]=interp(*zip(*xt),np.arange(104,132))
 xs=interp(np.arange(132),xs,fs,sm)
 u=feed(xs)
 force=grip(z,[[0,-f,0],[0,a*f,1.5],[0,(1-a)*f,0],[0,0,0],[0,0,0]])
 u[:,7:]+=force*curve([(start,0),(start+4,1),(102,1),(106,0)],fs)[:,None]
 more=grip(z,[[0,0,0],[0,0,0],[0,1,-1],[0,3,0],[0,3,0]])
 u[:,7:]+=more*curve([(32,0),(37,1),(99,1),(105,0)],fs)[:,None]*curl
 xs[:,7:]=np.clip(xs[:,7:],lo,hi)
 return fs,xs,u
def test(pr=3,det=False,**kw):
 fs,xs,u=right(**kw)
 err,arr=play(fs,xs,u,pr,det,131,startrest=False)
 print('max',err.max(0).round(1),err.argmax(0))
 np.savez('output',xs=xs,u=u,err=err,arr=arr)
if __name__=='__main__':test(2)
