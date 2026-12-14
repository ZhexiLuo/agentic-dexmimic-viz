from plan import *
import time,copy
A=np.load('points.npy',allow_pickle=True).item()
def refine(off=delta,dr=(8,-9,4),offset=(-4,1,0),release=115,ex=0,tilt=.65,extra=0,late=0,stretch=0):
 B=A.copy()
 B[121+ex]=B.pop(121)
 B[117+ex]=B.pop(117)
 B[26.5+late]=B.pop(26.5)
 xx=smooth(wave(sorted(B),[B[k] for k in sorted(B)]),10)
 pp,rr=objpath()
 # Correct the measured container attitude about the grip.
 amount=wave([32,47,88,104,117,124,129],[0,tilt,tilt,1,1,.15,0])
 shift=wave([32,52,85,105,117,124,129],[0,.6,.6,1,1,.15,0])
 pivot=np.array([-.069,0,.045])
 fixed=pp+rr.apply(pivot)
 rr=rr*Rot.from_rotvec(amount[:,None]*np.deg2rad(dr))
 pp=fixed-rr.apply(pivot)+shift[:,None]*np.array(offset)*.001
 pp+=wave([116,121,123,126,130],[0,1,1,0,0])[:,None]*rr.apply([0,-extra*.001,0])
 pose=world(xx,pp,rr)
 load=wave([33,40,99,107],[0,1,1,0])
 u=inv(pose,load,pp)
 v=vel(pose[:,7:])
 a=vel(v)
 u[:,7:]+=(v*(-m.actuator_biasprm[-22:,2])+a*m.dof_armature[-22:]+m.dof_frictionloss[-22:]*np.tanh(v*3))/m.actuator_gainprm[-22:,0]
 u[:,7:]+=wave([28,33,release-2,release+2],[0,1,1,0])[:,None]*off
 u[:,7:]=np.clip(u[:,7:],*lim)
 u[0]=pose[0]
 return u,pose
def stats(path,kp):
 ii=np.arange(136)
 sel=path[ii*10]
 dp=np.linalg.norm((sel[:,:3]-p)*1000,axis=1)
 dr=(r.inv()*rot(sel[:,3:7])).magnitude()*57.3
 diff=np.linalg.norm(kp[ii*10]-h,axis=2)*1000
 et=diff[:,tips].mean(1)
 vals=np.stack([dp,dr,diff.mean(1),et])
 return np.r_[vals.max(1),vals.argmax(1),[np.max(v) for v in np.split(et,[26,40,98,121])]]
def run(args):
 kw,seed=args
 u,pose=refine(**kw)
 path,kp=simulate(u,seed=seed)
 print(kw,seed,stats(path,kp).round().astype(int),flush=True)
if __name__=='__main__':
 import multiprocessing as mp
 with mp.Pool(4) as pool:
  pool.map(run,[(dict(extra=e,release=rl),sd) for sd in [-1,1,3,6] for e,rl in [(0,115),(6,113),(11,109)]],chunksize=1)
