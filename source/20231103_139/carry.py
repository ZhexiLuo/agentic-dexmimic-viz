from side import *
z=np.load('side.npy')
g=inv(z,po,ro)
def plan(f=12,a=.6,tx=0,ty=0,tz=0,curl=1,rx=0,ry=0,rz=0,verbose=False,offset=None):
 fs=np.arange(240,1021)/10
 xs=np.tile(z,(132,1))
 for i in range(31,132):
  rv=(r[i]*ro.inv()).as_rotvec()
  delta=np.clip((i-31)/7,0,1)
  t=p[i]+r[i].apply(np.array([tx,ty,tz])*.001)*delta+[0,0,.003]
  rt=r[i]*Rot.from_rotvec(np.array([rx,ry,rz])*np.pi/180*delta)
  xs[i]=world(g,t,rt)
 if offset is not None:xs[:,:3]+=offset
 xs=interp(np.arange(132),xs,fs,12)
 u=feed(xs)
 force=grip(z,[[0,-f,0],[0,a*f,1.5],[0,(1-a)*f,0],[0,0,0],[0,0,0]])
 u[:,7:]+=force*np.clip((fs-25)/4,0,1)[:,None]
 more=grip(z,[[0,0,0],[0,0,0],[0,1,-1],[0,3,0],[0,3,0]])
 u[:,7:]+=more*np.clip((fs-32)/5,0,1)[:,None]*curl
 return fs,xs,u
def roll(fs,xs,u,pr=5,det=False,end=102,off=False):
 reset(xs[0])
 d.qpos[:14]=rest
 if off:d.qpos[7]-=.4
 out=[]
 for j,x in enumerate(xs):
  i=round(fs[j])
  if i>end:break
  if j%10==0:
   out.append(metrics(i,x,pr and i%pr==0))
   if det and i%pr==0:
    e=local(fk(d.qpos[-29:]),p[i],r[i])-local(h[i],p[i],r[i])
    print('tips',e[fingers].round().astype(int).tolist(),'avg',e[fingers].mean(0).round(1),'objerr',(r[i].inv()*rot(d.qpos[3:7])).as_rotvec(degrees=True).round(1))
  step(u[j])
 return np.array(out)
if __name__=='__main__':
 roll(*plan(),pr=5,det=True,off=True)
