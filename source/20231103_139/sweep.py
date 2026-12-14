from physics import *
from multiprocessing import get_context
import time
def make(params):
 param,opt=params
 fs,xs,u=right(**param,change=lambda x:fix(x,**opt))
 return xs[0],u
def evaluate(arg):
 row,params,end=arg
 rt=make(params)
 st=envs[row].simulate(lt,rt,end)
 err=analyze(st)[:,[0,2,5,7]]
 return err,st
def stats(err):
 return np.rint(err.max(0)).astype(int).tolist()
def check_trials(trials,name="sweep",end=131):
 global lt,envs
 lt=targets('left.npz')
 envs=[Env(i) for i in range(5)]
 with get_context('fork').Pool(5) as pool:
  for i,params in enumerate(trials):
   t=time.time()
   results=pool.map(evaluate,[(j,params,end) for j in range(5)])
   err,st=[np.array(x) for x in zip(*results)]
   print(i,params,[stats(row) for row in err],round(time.time()-t,2),flush=True)
   np.savez(f'{name}{i}',err=err,st=st)
if __name__=='__main__':
 opts=dict(angle=14,offset=(5,2,0))
 variants=[({},opts),({},dict(opts,opening=(0,0,4))),({'sm':12},opts),({'sm':11,'move':(0,0,-2)},opts),({'sm':11,'f':16,'a':.55},opts),({'sm':11,'f':12,'a':.5},opts)]
 check_trials(variants)
