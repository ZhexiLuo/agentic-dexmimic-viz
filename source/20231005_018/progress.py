import refine as r
from refine import *
def sample(u,state_idx,end,inds=None):
    return measure(dr(u[:end*10+1],state_idx),0)

def metrics(u,end):
    a=np.stack([sample(u,i,end) for i in range(5)])
    print('peaks and final',np.c_[a[:,:,:4].max(1),a[:,-1]].round(1))
    return a

def job(uv):
    u,i=uv
    out=r.simulate(uv)
    g=measure(out,r.start)
    b,t,h,e,c=g.T
    ff=out[2][:,6:11]
    pen=np.maximum(g[:,:4]-[22,24,34,34],0)*[1.,1.45,1.,.85]
    bad=np.maximum(g[:,:4]-[28,28,38,44],0)*[1.,1.45,1.,.85]
    touch=np.minimum(c,6)+np.minimum(ff,3).sum(1)*.4
    hand=out[1]
    s=out[0]
    rel=(hand[:,tips]-s[:,None,:3])@Rot.from_quat(s[:,3:7],scalar_first=True).as_matrix()*1000
    good=np.linalg.norm(rel-[[-53,3,11],[-32,3,-12],[-57,4,-12],[-84,6,-12],[-109,6,-12]],axis=2).mean(1)
    return pen.max(0).sum()*.45+pen.sum(1).mean()+bad.max()*1.2+.08*(b.mean()+t.mean()+e.mean())+.24*good[-3:].mean()-.6*touch.mean()-touch[-3:].mean()*.85

def segment(u,name,knots,dim,sigma,end,iterations,seed=100):
    r.start=knots[0]-1
    r.state=[]
    for i in range(5):
        dr(u[:r.start*10],i)
        da=scenes[i][1]
        r.state.append(np.r_[da.qpos,da.qvel,da.qacc_warmstart])
    dim=dim*(len(knots)-2)
    es=cma.CMAEvolutionStrategy(np.zeros(dim),sigma,dict(popsize=14,verbose=-9,seed=seed))
    tic=time.time()
    us=u[:end*10+1]
    def value(s):
        return s.mean(1)+.65*s.max(1)
    best=value(np.array([[job((us,i)) for i in range(5)]]))[0]
    opt=u
    print(name,'initial',best)
    with Pool(6) as pool:
        for j in range(iterations):
            zz=es.ask()
            uv=[adjust(us,z,knots) for z in zz]
            scores=np.array(pool.map(job,[(x,i) for x in uv for i in range(5)],chunksize=2)).reshape(-1,5)
            av=value(scores)+.3*np.mean(np.square(zz),axis=1)
            es.tell(zz,av.tolist())
            if av.min()<best:
                best=av.min()
                opt=adjust(u,zz[av.argmin()],knots)
                np.save(name,opt)
            if j%10==0:
                print(j,round(time.time()-tic,2),round(es.sigma,3),round(np.mean(av),2),round(best,2))
                metrics(opt,end)
    np.save(name,opt)
    metrics(opt,end)
    return opt

if __name__=='__main__':
    a=sys.argv
    u=np.load(a[1])
    for j,spec in enumerate(a[3:]):
        nodes,amp,end,num=spec.split(':')
        u=segment(u,a[2]+str(j),list(map(int,nodes.split(','))),15,float(amp),int(end),int(num),seed=701+j)
