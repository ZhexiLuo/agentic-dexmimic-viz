from dr import *
from concurrent.futures import ThreadPoolExecutor
import sys
from scipy.interpolate import PchipInterpolator
from threading import local
state=local()
envs=[Env(k) for k in range(5)]
pool=ThreadPoolExecutor(10)
t0=time.time()
def cache(env,ctrl,init,cut):
 env.reset(init)
 env.forward(ctrl,0,cut)
 return copy.copy(env.d)
def evaluate(tup):
 k,ctrl,states,cut,end=tup
 e=envs[k]
 if not hasattr(state,'d'):state.d=mj.MjData(e.m)
 data=state.d
 mj.mj_copyData(data,e.m,states[k])
 out=np.empty((end-cut+1,140))
 fn(e.m._address,data._address,cut*10,end*10,*[x.ctypes.data for x in [ctrl,e.gains,e.bias,e.lag,e.perturb,out]])
 return out

def batch(ctrls,states,cut,end):
 items=[(k,ctrl,states,cut,end) for ctrl in ctrls for k in range(5)]
 return np.array(list(pool.map(evaluate,items))).reshape(len(ctrls),5,-1,140)
def stats(out,cut):
 E=np.stack([measure(x,cut) for x in out])
 pts=out[:,:,14:].reshape(5,-1,2,21,3)*1000
 o=out[:,:,:3]*1000
 off=pts[:,:,[0,0,1,1],[4,8,4,16]]-o[:,:,None,:]
 axes=mat(out[:,:,3:7].reshape(-1,4)).reshape(5,-1,3,3)
 tip=off@axes
 return E,tip
def initial(args):
 start,tgt,K=design(*args)
 return start,padded(start,dense(tgt)[np.minimum(1450,np.arange(1451)+1)])
def report(out,cut):
 E,tip=stats(out,cut)
 for i in range(0,E.shape[1],4):
  print(i+cut,'max',E[:,i,:6].max(0).round().astype(int),'roll',E[:,i,6].round().astype(int),'dev',E[:,i,7:].mean(0).round().astype(int),'z',tip[:,i,:,2].mean(0).round().astype(int),'y',tip[:,i,:,1].mean(0).round().astype(int),flush=True)

def random_search():
 start,ctrl=initial([55,42,8,20,5,4.5,0,12,-7,8])
 cut=44
 states=list(pool.map(lambda e:cache(e,ctrl,start,cut),envs))
 end=83
 base=ctrl.copy()
 rz=rot[:, :, 2]
 ry=rot[:, :, 1]
 rx=rot[:, :, 0]
 idx=np.arange(1451)/10
 X=CubicSpline(np.arange(146),rot)(idx)
 scale=np.interp(idx,[44,53,65,82,97,110],[0,0.65,1,1,1,0])
 def create(param):
  dx,dy,dz,dl,dr,lt,rt,rf,lf=param
  y=base.copy()
  for h in range(2):
   sign=2*h-1
   side=[dl,dr][h]
   tx=(dx*sign*X[:,:,0]+side*X[:,:,1]+(dz+sign*dy)*X[:,:,2])
   y[:,h,:3]+=scale[:,None]*tx*.001
   y[:,h,3:7]=quat(Rot.from_rotvec(scale[:,None]*[lt,rt][h]*X[:,:,0]*.01745).as_matrix()@mat(base[:,h,3:7]))
   y[:,h,7:]+=scale[:,None]*[lf,rf][h]*pressure[:,h]
   y[:,h,7:]=np.clip(y[:,h,7:],lo,hi)
  return padded(start,y)
 _,diff=initial([55,42,8,20,6,5.5,0,12,-7,8])
 pressure=(diff-base)[:,:,7:]
 rng=np.random.default_rng(234)
 shift=np.array([-1,0,-5,0,0,0,6,1,-1])
 std=np.array([5,5,6,6,6,6,6,1.4,1.4])
 samples=[]
 for rnd in range(7):
  pop=rng.normal(size=(16,9))*std+shift
  if not rnd:pop[0]=0
  cs=[create(p) for p in pop]
  sim=batch(cs,states,cut,end)
  for par,out in zip(pop,sim):
   E,tip=stats(out,cut)
   margin=np.maximum(E[:,:,:6]/[37,37,27,27,35,24]-1,0)
   a=norm(tip-np.array([[-133,-17,1],[-121,19,0],[150,19,1],[142,-18,0]]),axis=-1)
   loss=margin.max()*5+np.mean(margin)*20+np.mean(a)*.05+a.max()*.05+np.mean(abs(E[:,:,6]))*.02
   samples.append((loss,par))
  samples.sort(key=lambda x:x[0])
  elite=np.array([x[1] for x in samples[:6]])
  shift=elite.mean(0)
  std=std*.5+elite.std(0)*.5
  print(rnd,round(time.time()-t0),samples[0][0],samples[0][1].round(2),flush=True)
  np.savez('tmpbest',targets=create(samples[0][1]),initial=start)
 report(batch([create(samples[0][1])],states,cut,125)[0],cut)
if __name__=='__main__':random_search()
