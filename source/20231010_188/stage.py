from hold import *
import multiprocessing as mp
def settle():
 mj.mj_resetData(m,d)
 d.qpos[14:17]=[0,-1,1]
 d.qpos[-29:-26]=[0,-1,1]
 mj.mj_step(m,d,160)
 o=d.qpos[:7].copy()
 d.qpos[:14]=m.qpos0[:14]
 return o
rest=settle()
def apply(p,o):
 R=rot(o)*r[0].inv()
 return pose(o[:3]+R.apply(p[:3]-x[0]),R*rot(p),p[7:])
def openhand(p,final=False):
 o=rest if not final else np.r_[x[-1],q[-1]]
 d.qpos[:7]=o
 fk(p)
 pad=local(d.geom_xpos[pads])
 poses=[p]
 for j in range(1,23 if final else 18):
  i=17-j if not final else 138+j
  goal=local(ref[i])
  if j<=6:
   des=pad+np.array([[-min(4,j*1.3),0,j*8]]+[[min(11,j*2.5),0,j*2]]*4)
   a=solve(poses[-1],goal,des,weight=[12,4,4,4,4],gap=min(4,j*1.2),reg=1.2,n=11)
  else:
   a=solve(poses[-1],goal,gap=5,reg=.6,n=10)
  poses.append(a)
 d.qpos[:14]=m.qpos0[:14]
 return np.array(poses if final else poses[::-1])
def sample(i):
 g=hand[i]
 z,err=fit_obj(g,i,table=i<37 or i>=125)
 b,o=transform(g,i,z)
 return o
def build2(k=11):
 global hand
 data=np.load(f'opt{k}.npz')
 p=data['p']
 a=data['a']
 frames=np.arange(161)
 alpha=smoothstep((frames-22)/9)*smoothstep((133-frames)/9)
 hand=interp([p,a],[0,1],alpha,0)
 with mp.Pool(5) as pool:
  obj=np.array(pool.map(sample,range(161)))
 obj[:21]=rest
 end=np.r_[x[-1],q[-1]]
 obj[138:]=end
 for i in range(131,138):
  w=(i-131)/7
  obj[i,:3]=(1-w)*obj[i,:3]+w*end[:3]
  obj[i,3:]=Slerp([0,1],rot(np.array([obj[i],end])))(w).as_quat(scalar_first=True)
 poses=np.array([apply(g,o) for g,o in zip(hand,obj)])
 poses[:18]=openhand(poses[17])
 poses[138:]=openhand(poses[138],True)
 np.savez(f'base{k}',poses=poses,obj=obj)
def pack(ps,u):
 l=np.load('left.npz')['q']
 lc=feed(l)
 lc[:,7:]=np.clip(lc[:,7:],*m.actuator_ctrlrange[:22].T)
 np.savez_compressed('plan',initial=np.r_[l[0],ps[0]],commands=np.c_[lc,u])
def commands(k,force=10,sigma=9,first=16,vertical=0,off=0):
 basefile=np.load(f'base{k}.npz')
 poses=basefile['poses']
 t=np.arange(1601)/10
 ps=interp(poses,np.arange(161),t,sigma)
 ps[:,2]+=vertical*.001*smoothstep((t-10)/4)*smoothstep((24-t)/4)
 load=smoothstep((t-19)/3)*smoothstep((138-t)/5)
 u=feed(ps,load)
 fs=np.array([[force,0,.6],[-.25*force,0,.6],[-.55*force,0,.5],[-.20*force,0,.2],[0,0,0]])
 dq=squeeze(np.load(f'opt{k}.npz')['p'],fs)
 u[:,7:]=np.clip(u[:,7:]+dq*(smoothstep((t-first)/2)*smoothstep((140-t)/2.7))[:,None],lo,hi)
 return ps,u,basefile['obj']
def calc(params):
 k,g,h=params
 ps,u,obj=commands(k,force=g,vertical=h)
 s=sim(ps[0],u[:505])
 v=analyze(s[::10],obj[:51])
 a=diagnose(s,verbose=False)
 return params,a.max(0).round(1),v[[20,30,50]].round().astype(int).tolist()
if __name__=='__main__':
 import sys
 cases=list(map(int,sys.argv[1:]))
 for k in cases:
  if not Path(f'base{k}.npz').exists():build2(k)
  ps,u,obj=commands(k)
  if k==cases[0]:
   pack(ps,u)
   s=sim(ps[0],u)
   np.save('simk',s)
   diagnose(s,ps[::10])
  print('base',k,flush=True)
 with mp.Pool(6) as pool:
  for res in pool.imap(calc,itertools.product(cases,[8,13],[0,2])):print(*res)
