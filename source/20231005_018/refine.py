from carry import *
from scipy.interpolate import make_interp_spline
from functools import lru_cache
from itertools import repeat
import os
def adjust(u,z,knots,scale=1):
    start=knots[0]*10
    end=min(knots[-1]*10,len(u))
    z=z.reshape(len(knots)-2,-1)
    y=CubicSpline(knots,np.vstack([z[0]*0,z,z[-1]*0]),bc_type='clamped')(np.arange(start,end)/10)*scale
    out=u.copy()
    x=out[start:end]
    x[:,:3]+=rr[0].apply(y[:,:3]*[.025,.05,.06])
    a=Rot.from_rotvec(y[:,3:6]*[.3,.18,.18])
    w=Rot.from_quat(x[:,3:7],scalar_first=True)
    x[:,3:7]=(rr[0]*a*rr[0].inv()*w).as_quat(scalar_first=True)
    for i in [12,16,20,25]:
        x[:,i:i+4]+=y[:,11:15]*[.12,.09,.2,.2]
    x[:,7:12]+=y[:,6:11]*[.14,.1,.15,.11,.19]
    if y.shape[1]>15:
        x[:,12:16]+=y[:,15:19]*[.1,.06,.17,.19]
        x[:,16:20]+=y[:,19:23]*[.1,.06,.17,.19]
    x[:,7:]=np.clip(x[:,7:],lo,hi)
    return out

def measure(out,start):
    s,k,f=out
    n=len(s)
    r=Rot.from_quat(s[:,3:7],scalar_first=True)
    b=(rr[start:start+n].inv()*r).magnitude()*57.296
    e=np.linalg.norm(k-human[start:start+n],axis=2)*1000
    tip=e[:,tips].mean(1)
    hand=e.mean(1)
    delta=s[:,:3]-p[start:start+n]
    E=(r.as_matrix()-rr[start:start+n].as_matrix())
    pts=np.array([[-.12,0,0],[-.06,0,0],[0,0,0],[.07,.026,0],[.07,-.026,0],[.13,.03,0],[.13,-.03,0]])
    err=np.linalg.norm(delta[:,None]+pts@E.transpose(0,2,1),axis=2).mean(1)*1e3
    c=np.minimum(f[:,6],f[:,7:11].sum(1))
    return np.column_stack((b,tip,hand,err,c))

def loss(out,start):
    v=measure(out,start)
    b,tip,hand,err,c=v.T
    n=len(b)
    l=np.maximum(v[:,:4]-[22,22,33,32],0)
    danger=l@[.85,1.1,1,.7]
    f=out[2][:,6:11]
    contact=np.minimum(c,6)*.5+np.minimum(f,3).sum(1)*.25
    rel=(out[1][:,tips]-out[0][:,None,:3])@Rot.from_quat(out[0][:,3:7],scalar_first=True).as_matrix()*1000
    good=np.linalg.norm(rel-[[-53,3,11],[-32,3,-12],[-57,4,-12],[-84,6,-12],[-109,6,-12]],axis=2).mean(1)
    return danger.mean()+.6*danger.max()+.3*l.max(0).sum()+.17*(err.mean()+b.mean())+.25*good[-3:].mean()-1.8*contact[-4:].mean()-.5*contact.mean()

def simulate(inp):
    u,i=inp
    mo,da,g,bias,inds=scenes[i]
    v=np.vstack([initial,u])[inds[start*10:len(u)]]
    v[:,7:]-=bias
    return simpart(i,v,g,mo,da)

def simpart(i,u,g,mo,da):
    n=(len(u)+9)//10
    s=np.empty((n,36))
    k=np.empty((n,21,3))
    f=np.zeros((n,12))
    lib.roll(mo._address,da._address,state[i].ctypes.data,u.ctypes.data,len(u),s.ctypes.data,k.ctypes.data,f.ctypes.data,g.ctypes.data)
    return s,k,f

def objective(inp):
    return loss(simulate(inp),start)

def report5(u):
    for i in range(5):
        v=measure(dr(u,i),0)
        print(i,'max',v.max(0).round(1),'loc',v.argmax(0),'end',v[-1].round(1),'grip',v[17:,4].round(1)[:17])

def solve(u,name,knots,dim,sigma,end,iterations,seed=12,which=range(5)):
    global start,state
    start=max(0,knots[0]-1)
    state=[]
    for i in range(5):
        dr(u[:start*10],i)
        da=scenes[i][1]
        s=da.qpos.copy()
        state.append(np.r_[s,da.qvel,da.qacc_warmstart])
    es=cma.CMAEvolutionStrategy(np.zeros(dim*(len(knots)-2)),sigma,dict(popsize=16,verbose=-9,seed=seed))
    tic=time.time()
    us=u[:end*10+1]
    def printstat(j,score):
        current=adjust(u,es.best.x,knots)
        np.save(name,current)
        print(j,round(time.time()-tic,2),round(es.sigma,3),round(np.mean(score),2),round(es.best.f,2))
        report5(current[:end*10+1])
    with Pool(6) as pool:
        for j in range(iterations):
            zz=es.ask()
            uv=[adjust(us,z,knots) for z in zz]
            scores=np.array(pool.map(objective,[(x,i) for x in uv for i in which],chunksize=2)).reshape(-1,len(which))
            av=scores.mean(1)+.4*scores.max(1)+.2*np.mean(np.square(zz),axis=1)
            es.tell(zz,av.tolist())
            if j%10==0: printstat(j,av)
    printstat(iterations,av)
    return np.load(name+'.npy')
if __name__=='__main__':
    args=sys.argv[1:]
    if args[0]=='init':
        u=np.load('plan.npz')['q'][:,29:]
        np.save('origin',u)
    else:u=np.load(args[0])
    solve(u,args[1],list(map(int,args[2].split(','))),int(args[3]),float(args[4]),int(args[5]),int(args[6]))
