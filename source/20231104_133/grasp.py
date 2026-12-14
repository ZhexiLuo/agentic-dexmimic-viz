from finalopt import *
def strengthen(name,src,cut=94,end=124,n=24,rounds=12):
 plan=np.load(src+'.npz')
 start,base=plan['initial'],plan['targets']
 states=list(pool.map(lambda e:cache(e,base,start,cut),envs))
 rate=gf(np.interp(tt,[cut,103,110,118],[0,1,1,0]),6)
 rate[tt<=cut]=0
 def create(param):
  y=base.copy()
  for h in range(2):
   press=param[h*15:h*15+9]
   trans=param[h*15+9:h*15+12]
   angle=param[h*15+12:h*15+15]
   fingers=np.array([7,8,9,10,11,12+8*h,13+8*h,14+8*h,15+8*h])
   y[:,h,:][:,fingers]+=rate[:,None]*press
   y[:,h,7:]=np.clip(y[:,h,7:],lo,hi)
   y[:,h,:3]+=rate[:,None]*trans*.001
   y[:,h,3:7]=quat(Rot.from_rotvec(rate[:,None]*angle*.01745).as_matrix()@mat(base[:,h,3:7]))
  return padded(start,y)
 rng=np.random.default_rng(138)
 shift=np.zeros(30)
 std=np.array([.022,.012,.028,.02,.07,.032,.02,.075,.055,7,7,6,1.6,1.6,1.6]*2)
 samples=[]
 for rnd in range(rounds):
  pop=rng.normal(size=(n,len(shift)))*std+shift
  pop[0]=shift
  cs=[create(p) for p in pop]
  sim=batch(cs,states,cut,end)
  for par,out in zip(pop,sim):
   M,tip=assess(out,cut)
   ratio=M/[40,40,30,30,49,29,42,25]
   loss=np.max(ratio)+.4*np.sort(ratio.max(1).ravel())[-6:].mean()+np.mean(np.maximum(ratio.max(axis=2)-.75,0))*.5
   samples.append((loss,par,M.max((0,1))))
  samples.sort(key=lambda x:x[0])
  elite=np.array([x[1] for x in samples[:max(4,n//4)]])
  shift=elite.mean(0)
  std=std*.4+elite.std(0)*.6
  loss,best,worst=samples[0]
  print(name,rnd,round(time.time()-t0),round(loss,3),worst.round(1),flush=True)
  np.savez(name,targets=create(best),initial=start)
if __name__=='__main__':
 strengthen("tight","mix",95,145,28,15)
 check("tight")
