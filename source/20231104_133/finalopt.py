from dip import *
def refine_plan(name,src,cut,center,width,n=20,rounds=10,seed=47):
 plan=np.load(src+'.npz')
 start,base=plan['initial'],plan['targets']
 states=list(pool.map(lambda e:cache(e,base,start,cut),envs))
 tv=tt-cut
 prof=np.exp(-.5*((tt-center)/width)**2)
 prof[tt<=cut]=0
 prof*=np.clip((tt-cut)/3,0,1)
 f=prof+.207*np.gradient(prof)*30+.0108*np.gradient(np.gradient(prof))*900
 f[tt<=cut]=0
 def create(param):
  y=base.copy()
  for h in range(2):
   off=param[6*h:6*h+3]
   angle=param[6*h+3:6*h+6]
   y[:,h,:3]+=f[:,None]*off*.001
   y[:,h,3:7]=quat(Rot.from_rotvec(f[:,None]*angle*.01745).as_matrix()@mat(base[:,h,3:7]))
  return padded(start,y)
 rng=np.random.default_rng(seed)
 shift=np.array([3,-4,6,0,0,0,3,-4,6,0,0,0])
 std=np.array([6,6,6,2,2,2]*2)
 samples=[]
 for rnd in range(rounds):
  pop=rng.normal(size=(n,len(shift)))*std+shift
  pop[0]=shift
  if not rnd:pop[1]=0
  cs=[create(p) for p in pop]
  sim=batch(cs,states,cut,145)
  for par,out in zip(pop,sim):
   M,tip=assess(out,cut)
   ratio=M/[40,40,30,30,49,29,42,25]
   loss=np.max(ratio)+.40*np.sort(ratio.max(1).ravel())[-6:].mean()+np.mean(np.maximum(ratio.max(axis=2)-.75,0))*.5
   samples.append((loss,par,M.max((0,1))))
  samples.sort(key=lambda x:x[0])
  elite=np.array([x[1] for x in samples[:max(4,n//4)]])
  shift=elite.mean(0)
  std=std*.45+elite.std(0)*.55
  loss,best,worst=samples[0]
  print(name,rnd,round(time.time()-t0),round(loss,3),worst.round(1),best.round(2),flush=True)
  np.savez(name,targets=create(best),initial=start)
if __name__=='__main__':
 refine_plan("take","finish",100,110,4.3,20,10)
 check("take")
