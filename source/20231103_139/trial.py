from carry import *
pk,qk=task.demo.part_pose('target')
rk=rot(qk)
def moving(j):
 d.qpos[7:14]=np.r_[pk[j],qk[j]]
 d.qvel[6:12]=0
def trajectory(f=13,a=.6,tx=-15,ty=10,tz=-11,curl=2,rx=9,ry=-15,rz=-6,extra=None):
 fs,xs,u=plan(f,a,tx,ty,tz,curl,rx,ry,rz)
 if extra is not None:
  shift=interp(np.arange(132),np.column_stack((extra,np.tile([1.,0,0,0],(132,1)))),fs,12)[:,:3]
  xs[:,:3]+=shift
  v=np.gradient(shift,axis=0)*300
  acc=np.gradient(v,axis=0)*300
  u[:,:3]+=shift+(.208*v+.0108*acc)
 return fs,xs,u
def play(fs,xs,u,pr=5,det=False,end=102,follow=True,dr=None,startrest=True):
 reset(xs[0])
 if startrest:d.qpos[:14]=rest
 out=[]
 positions=[]
 for j,x in enumerate(xs):
  i=round(fs[j])
  if i>end:break
  if follow:moving(i)
  if j%10==0:
   out.append(metrics(i,x,pr and i%pr==0))
   positions.append(d.qpos.copy())
   if det and i%pr==0:
    e=local(fk(d.qpos[-29:]),p[i],r[i])-local(h[i],p[i],r[i])
    print('tips',e[fingers].round().astype(int).tolist(),'avg',e[fingers].mean(0).round(1),'objerr',(r[i].inv()*rot(d.qpos[3:7])).as_rotvec(degrees=True).round(1))
  if dr:dr(j,u)
  else:step(u[j])
 return np.array(out),np.array(positions)
if __name__=='__main__':
 for param in [{},dict(ty=9,tx=-22,tz=-8,ry=-20,rz=-2),dict(ty=9,tx=-20,tz=-8,ry=-16,rz=-7)]:
  err,arr=play(*trajectory(**param),pr=4)
  print(param,err.max(0).round(1))
