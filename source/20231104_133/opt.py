from search import *
P0,Q0=d.part_pose('target')
tt=np.arange(1451)/10
X=CubicSpline(np.arange(146),rot)(tt)
def assess(out,cut):
 E,tip=stats(out,cut)
 n=E.shape[1]
 cup=out[:,:,7:14]
 dx=norm(cup[:,:,:3]-P0[cut:cut+n],axis=-1)*1e3
 da=2*np.arccos(np.clip(abs(np.sum(cup[:,:,3:]*Q0[cut:cut+n],axis=-1)),0,1))*57.3
 ax=mat(out[:,:,3:7].reshape(-1,4)).reshape(5,-1,3,3)[:,:,:,0]
 diff=ax-mat(qref[cut:cut+n])[:,:,0]
 surf=np.sqrt(E[:,:,4]**2+np.sum(diff**2,axis=-1)*95**2)
 return np.concatenate((E[:,:,:4],surf[:,:,None],E[:,:,5,None],dx[:,:,None],da[:,:,None]),axis=2),tip
def optimize(name,src,cut,end,entry,hold,fade,guess,scale,rounds=8,n=16,seed=52):
 plan=np.load(src+'.npz')
 start,base=plan['initial'],plan['targets']
 states=list(pool.map(lambda e:cache(e,base,start,cut),envs))
 factor=gf(np.interp(tt,[cut,entry,hold,fade],[0,1,1,0]),6)
 factor[:cut*10]=0
 def create(param):
  y=base.copy()
  s=slice(cut*10,fade*10+20)
  for h in range(2):
   off=param[6*h:6*h+3]
   angle=param[6*h+3:6*h+6]
   y[s,h,:3]+=factor[s,None]*(X[s]@off)*.001
   y[s,h,3:7]=quat(Rot.from_rotvec(factor[s,None]*(X[s]@angle)*.01745).as_matrix()@mat(base[s,h,3:7]))
   if len(param)>12:
    fingers=np.array([7,8,9,10,11,12+8*h,13+8*h,14+8*h,15+8*h])
    y[s,h,:][:,fingers]+=factor[s,None]*param[12+h*9:21+h*9]
    y[s,h,7:]=np.clip(y[s,h,7:],lo,hi)
  return padded(start,y)
 rng=np.random.default_rng(seed)
 shift=np.array(guess)
 std=np.array(scale)
 samples=[]
 for rnd in range(rounds):
  pop=rng.normal(size=(n,len(shift)))*std+shift
  pop[0]=shift
  if not rnd:pop[1]=0
  cs=[create(p) for p in pop]
  sim=batch(cs,states,cut,end)
  for par,out in zip(pop,sim):
   M,tip=assess(out,cut)
   ratio=M/[38,38,28,28,43,25,38,23]
   penalty=np.maximum(ratio-.8,0)
   worst=ratio.max()
   a=norm(tip[:,:max(1,112-cut)]-np.array([[-133,-17,1],[-121,19,0],[150,19,1],[142,-18,0]]),axis=-1)
   loss=worst+np.mean(penalty.max(axis=1))*.65+np.mean(penalty.max(axis=2))*.75+ratio[:,:,5].mean()*.15
   if cut<108:loss+=a.mean()*.004+a.max()*.004
   loss+=.003*norm(par/scale)
   samples.append((loss,par,M.max((0,1))))
  samples.sort(key=lambda x:x[0])
  elite=np.array([x[1] for x in samples[:max(4,n//4)]])
  shift=elite.mean(0)
  std=std*.4+elite.std(0)*.6
  loss,best,worst=samples[0]
  print(name,rnd,round(time.time()-t0),round(loss,3),worst.round(1),best.round(2),flush=True)
  np.savez(name,targets=create(best),initial=start)
 report(batch([create(best)],states,cut,145)[0],cut)

if __name__=='__main__':
 sigma=[6,7,7,6,4,4]*2
 optimize('mid','tmpbest',53,105,68,101,115,[0,-3,2,1,0,0,0,0,-4,4,0,0],sigma,9,20)
 optimize('end','mid',91,145,105,122,136,[5,-25,0,0,0,0,-5,0,0,0,0,0],[11,10,9,6,5,5]*2,10,20)
