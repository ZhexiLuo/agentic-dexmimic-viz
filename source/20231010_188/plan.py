from air import *
from pathlib import Path
from scipy.spatial.transform import Slerp
import glob
pts=np.load(glob.glob('batches/*taco188/inputs/metric-specs/tracking/surface_points.npz')[0])['points'][0]*1e3
pts=base.inv().apply(r[0].apply(pts))
def smoothstep(v):
 t=np.clip(v,0,1)
 return t*t*(3-2*t)
def interp(ps,ind,ts,sig):
 ps=np.array(ps)
 ps[:,3:7]*=np.cumprod(np.r_[1,np.sign((ps[1:,3:7]*ps[:-1,3:7]).sum(1))])[:,None]
 y=CubicSpline(ind,ps,bc_type='clamped')(np.clip(ts,ind[0],ind[-1]))
 if sig:y=smooth(y,sig,axis=0,mode='nearest')
 y[:,3:7]=rot(y).as_quat(scalar_first=True)
 y[:,7:]=np.clip(y[:,7:],lo,hi)
 return y
def fit_obj(p,frame,last=None,table=True,bias=0.):
 fk(p)
 y=local(d.xpos[ids])
 goal=href[frame]
 wr=loc[frame].inv()
 def fn(z,report=False):
  R=Rot.from_rotvec(z[:3]/100)
  b=R.apply(y)+z[3:]
  s=np.linalg.norm(b-goal,axis=1)
  sur=np.linalg.norm(R.apply(pts)+z[3:]-pts,axis=1)
  if report:return np.array([s.mean(),s[T].mean(),sur.mean(),np.linalg.norm(z[:3])*.573])
  cost=sum((v/w)**6 for v,w in zip([s.mean(),s[T].mean(),sur.mean(),np.linalg.norm(z[:3])],[37,27,43,42]))
  if last is not None:cost+=.0006*((z-last)**2).sum()
  if table:
   down=wr.as_matrix()[2]
   zmin=(np.r_[R.apply(pts),b]+z[3:])@down+(x[frame,2]-.75)*1e3
   slack=np.r_[np.full(len(pts),2),np.full(21,12)]
   cost+=.04*(np.minimum(zmin-slack,0)**2).sum()
  return cost
 z=minimize(fn,np.zeros(6) if last is None else last,method='BFGS',options=dict(maxiter=35)).x
 return z,fn(z,True)
def transform(p,i,z):
 R=loc[i].inv()*Rot.from_rotvec(z[:3]/100)
 xyz=x[i]+loc[i].inv().apply(z[3:])*.001
 return pose(xyz+R.apply(local(p[:3]))*.001,R*base.inv()*rot(p),p[7:]),pose(xyz,R*base.inv()*r[0],[])
def reach(p,final=False):
 g=local(ref[18])
 poses=[p]
 fk(p)
 pad=local(d.geom_xpos[pads])
 for j in range(1,19 if not final else 23):
  i=18-j if not final else 138+j
  if final:
   d.qpos[:7]=np.r_[x[-1],q[-1]]
   pad0=local(d.geom_xpos[pads]) if j==1 else pad0
  goal=local(ref[i])
  if j<=5:
   desire=(pad if not final else pad0)+np.array([[-min(5,j*2),0,j*9]]+[[min(12,j*3),0,j*1.7]]*4)
   a=solve(poses[-1],goal,desire,weight=[10,5,5,5,5],gap=min(4,j*1.5),reg=1,n=9)
  else:
   a=solve(poses[-1],goal,gap=4,reg=.8,n=12)
  poses.append(a)
 d.qpos[:14]=m.qpos0[:14]
 return np.array(poses if final else poses[::-1])
def plan(idx=0):
 p=np.load(f'pinch{idx}.npy')
 a=np.load(f'air{idx}3.npz')['p']
 poses=reach(p).tolist()
 obj=[np.r_[x[0],q[0]]]*19
 z=np.zeros(6)
 for i in range(19,139):
  w=smoothstep((i-21)/11)*smoothstep((137-i)/12)
  g=interp([p,a],[0,1],[w],0)[0]
  z,err=fit_obj(g,i,z,i<=45 or i>=120)
  if i<22:z*=smoothstep((i-18)/4)
  if i>133:
   end=np.r_[(loc[i]*r[-1]*r[0].inv()*base).as_rotvec()*100,loc[i].apply(x[-1]-x[i])*1000]
   z+=(end-z)*smoothstep((i-133)/5)
  b,o=transform(g,i,z)
  poses.append(b)
  obj.append(o)
  if i<=43 or i>=120 or i%10==0: print(i,err.round(1),z.round().astype(int),local(o[:3]).round().astype(int))
 poses+=reach(poses[-1],True)[1:].tolist()
 obj+=[np.r_[x[-1],q[-1]]]*22
 return np.array(poses),np.array(obj)
def control(poses,idx=0,sigma=9,fs=None):
 if fs is None:fs=np.array([[8,0,.4],[-4,0,.6],[-3,0,.5],[-1,0,.2],[0,0,0]])
 t=np.arange(1601)/10
 ps=interp(poses,np.arange(161),t,sigma)
 load=smoothstep((t-18)/4)*smoothstep((139-t)/5)
 u=feed(ps,load)
 orig=np.load(f'pinch{idx}.npy')
 aq=np.load(f'air{idx}3.npz')['p']
 dq=squeeze(orig,fs)
 da=squeeze(aq,fs)
 w=(smoothstep((t-21)/11)*smoothstep((137-t)/12))[:,None]
 u[:,7:]=np.clip(u[:,7:]+(dq+(da-dq)*w)*(smoothstep((t-16.5)/2.7)*smoothstep((140-t)/2.7))[:,None],lo,hi)
 return ps,u
def diagnose(s,plan=None,verbose=True):
 res=[]
 for i,state in enumerate(s[::10]):
  d.qpos[:]=state
  mj.mj_fwdPosition(m,d)
  e=np.linalg.norm(d.xpos[ids]-ref[i],axis=1)*1e3
  diff=(loc[i]*rot(state)*r[0].inv()*base)
  offsets=loc[i].apply(state[:3]-x[i])*1e3
  surf=np.linalg.norm(diff.apply(pts)+offsets-pts,axis=1).mean()
  errors=np.array([e.mean(),e[T].mean(),surf,diff.magnitude()*57.3])
  res.append(errors)
  if verbose and (i<42 or i>=120 or i%10==0):
   print(i,errors.round(1), 'o',local(state[:3]).round().astype(int),'wr',(1000*(state[-29:-26]-plan[i,:3])).round().astype(int) if plan is not None else '')
 return np.array(res)
if __name__=='__main__':
 import sys
 idx=int(sys.argv[1])
 file=f'path{idx}.npz'
 if not Path(file).exists():
  poses,obj=plan(idx)
  np.savez(file,poses=poses,obj=obj)
 poses=np.load(file)['poses']
 ps,u=control(poses,idx)
 s=sim(ps[0],u)
 np.save(f'run{idx}',s)
 diagnose(s,poses)
