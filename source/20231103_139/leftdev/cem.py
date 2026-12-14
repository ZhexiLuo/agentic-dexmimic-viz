from adapt import *
from concurrent.futures import ProcessPoolExecutor
from scipy.interpolate import CubicSpline
import sys
n=22
sc=np.array([9,10,8,6,9,12,8,6,9,12,6,6,9,9,7,3,.2,.2,.22,.20,.75,.75])
mu=np.array([2,-12,-2,6,6,-17,-4,6,0,-6,-1,1,0,4,-2,0,0,.0,0,0,0,0])
seed0=rev(mode=1,dx=2,dz=-4)
def candidate(v,track=seed0):
    tr=path2(v[:18],track=track)
    u=curve([(96,0),(103,1),(108,1),(112,0)])
    tr[:,8]+=u*v[18]
    tr[:,9]+=u*v[19]
    tt=np.arange(132)+curve([(98,0),(106,v[20]),(111,v[21]),(116,0)])
    tr=CubicSpline(np.arange(132),tr)(tt)
    return tr
def objective(out):
    raw=stats(out)[85:]
    errs=raw/np.array([40,30,50,30])
    worst=errs.max(0)
    score=worst.max() + .20*worst.mean() + .20*(errs**3).mean()**(1/3)
    score+=.45*np.maximum(errs-.95,0).mean()
    return score
def initialize(k):
    global trials
    x,a,sm=build(seed0)
    trials=[Trial(i,x,a,cut=770) for i in k]
def measure(v):
    _,a,_=build(candidate(v))
    outs=[trial(a) for trial in trials]
    vals=np.array([objective(out) for out in outs])
    return vals.max()*.6+vals.mean()*.4,outs
def search(group,gen=20,batch=16):
    initialize(group)
    name=''.join(map(str,group))
    rng=np.random.default_rng(140+sum(group))
    best=np.inf
    mean=mu
    std=sc.copy()
    archive=[]
    savepath=f'result{name}'
    for i in range(gen):
        t=perf_counter()
        candidates=mean+std*rng.normal(size=(batch,n))
        for v in candidates:
            val,outs=measure(v)
            archive.append((val,v))
            if val<best:
                best=val
                np.save(savepath+'.npy',v)
                print('best',i,round(best,3),v.round(2).tolist())
                for k,out in zip(group,outs):
                    perf(out)
                    np.save(f'out{name}_{k}.npy',out)
        archive.sort(key=lambda rec:rec[0])
        top=np.array([v for val,v in archive[:max(4,batch//3)]])
        archive=archive[:2]
        mean=.15*mean+.85*top.mean(0)
        std=np.maximum(sc*.10,.55*std+.52*top.std(0))
        print(f'{i} {best:.3f} {perf_counter()-t:.1f}')
if __name__=='__main__':
    search([int(i) for i in sys.argv[1]])
