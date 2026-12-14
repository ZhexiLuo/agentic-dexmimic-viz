from plan import *
import time
def grasp_pose(i):
 return np.load('pinch%d.npy'%i)
def build(idx=0,start=20,end=32,f=1,wall=0):
 p=grasp_pose(idx)
 a=np.load(f'air{idx}3.npz')['p']
 data=np.load(f'path{idx}.npz')
 poses=data['poses']
 obj=data['obj']
 frames=np.arange(161)
 alpha=smoothstep((frames-start)/(end-start))*smoothstep((137-frames)/12)*f
 hand=interp([p,a],[0,1],alpha,0)
 if wall>0:
  obj[18:wall,:]=obj[0]
 for i in range(18,139):
  trans=rot(obj[i])*r[0].inv()
  poses[i]=pose(obj[i,:3]+trans.apply(hand[i,:3]-x[0]),trans*rot(hand[i]),hand[i,7:])
 return poses,obj
def ctrl(idx=0,start=20,end=32,f=1,wall=20,force=8,sigma=10,close=17):
 poses,obj=build(idx,start,end,f,wall)
 u0=grasp_pose(idx)
 a=np.load(f'air{idx}3.npz')['p']
 t=np.arange(1601)/10
 ps=interp(poses,np.arange(161),t,sigma)
 load=smoothstep((t-19)/3)*smoothstep((139-t)/5)
 u=feed(ps,load)
 fs=np.array([[force,0,.5],[-.45*force,0,.6],[-.4*force,0,.5],[-.15*force,0,.2],[0,0,0]])
 dq=squeeze(u0,fs)
 da=squeeze(a,fs)
 w=(smoothstep((t-start)/(end-start))*smoothstep((137-t)/12)*f)[:,None]
 u[:,7:]=np.clip(u[:,7:]+(dq+(da-dq)*w)*(smoothstep((t-close+1)/2.5)*smoothstep((140-t)/2.7))[:,None],lo,hi)
 return ps,u,obj
def drift(s,ps):
 tr=rot(ps)*rot(s[:,-29:]).inv()
 angle=(loc[:len(ps)]*tr*rot(s)*r[0].inv()*base).as_rotvec()*57.3
 dp=loc[:len(ps)].apply(ps[:,:3]+tr.apply(s[:,:3]-s[:,-29:])-x[:len(ps)])*1000
 return np.c_[dp,angle]
def analyze(s,obj):
 t=rot(obj).inv()*rot(s)
 return np.c_[(base.inv()*r[0]).apply(rot(obj).inv().apply(s[:,:3]-obj[:,:3]))*1e3,(base.inv()*r[0]*t*r[0].inv()*base).as_rotvec()*57.3]
def run(arg):
 ix,kwargs=arg
 ps,u,obj=ctrl(**kwargs)
 s=sim(ps[0],u[:501])
 v=analyze(s[::10],obj[:51])
 sel=v[[20,24,32,50]]
 return ix,kwargs,sel.round().astype(int).tolist()
if __name__=='__main__':
 import multiprocessing as mp
 jobs=[dict(idx=i,f=f,force=g) for i in [0,1] for f in [0,.5,1] for g in [6,10,14]]
 with mp.Pool(5) as pool:
  for item in pool.imap(run,enumerate(jobs)):print(*item)
