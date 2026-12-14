from opening import *
import sys
from multiprocessing import get_context
def optimize(initial,std,infer,name,seed=483,gen=32,batch=20):
    rng=np.random.default_rng(seed)
    mean=initial
    sd=std.copy()
    best=np.inf
    archive=[]
    for i in range(gen):
        now=perf_counter()
        samples=mean+rng.normal(size=(batch,len(initial)))*sd
        if i==0:samples[0]=mean
        for v in samples:
            val,details=infer(v,best)
            archive.append((val,v))
            if val<best:
                best=val
                np.save(f'{name}.npy',v)
                print(f'best {i} {best:.3f}',v.round(2).tolist())
                for k,out in details:
                    perf(out)
                    np.save(f'{name}_{k}.npy',out)
        archive.sort(key=lambda pair:pair[0])
        top=np.array([v for val,v in archive[:max(5,batch//3)]])
        archive=archive[:3]
        mean=.12*mean+.88*top.mean(0)
        sd=np.maximum(std*.05,sd*.48+top.std(0)*.6)
        print(f'iter {i} {best:.3f} {perf_counter()-now:.1f}')
def make_obj(ks,fn,step=755):
    trials=[(k,Trial(k,x,a,cut=step)) for k in ks]
    def evaluate(v,best):
        track=fn(v)
        _,act,_=build(track)
        vals=[]
        outs=[]
        for k,trial in trials:
            out=trial(act)
            val=objective2(out)
            vals.append(val)
            outs.append((k,out))
            if val>best*1.25:break
        return max(vals)*.77+np.mean(vals)*.23,outs
    return evaluate
def make2(v):
    return candidate(v,new)
def launch():
    ks=list(map(int,sys.argv[1]))
    ini=np.load('result2.npy')
    scale=np.array([8,9,6,4,8,10,7,4,7,8,5,5,6,7,7,4,.15,.18,.14,.15,.5,.4])
    obj=make_obj(ks,make2)
    optimize(ini,scale,obj,'final'+sys.argv[1],seed=314+ks[0],gen=35,batch=15)
if __name__=='__main__':launch()
