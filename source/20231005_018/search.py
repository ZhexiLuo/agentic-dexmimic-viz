from lift import *
import cma,sys
from multiprocessing import Pool

x0=np.load('path.npy')
initial=world(x0[0])
t=np.arange(28)
tip=np.array([-60.,0,0])
a0=Rot.from_rotvec(x0[:,3:6])
def commands(z):
    x=x0.copy()
    z=z.reshape(-1,15)
    y=PchipInterpolator([0,5,10,14,18,22,27],np.vstack([z[0]*0,z[0]*0,z,z[-1]]))(t)
    a=Rot.from_euler('xyz',y[:,3:6]*[.23,.07,.07])
    x[:,:3]=a.apply(x[:,:3]-tip)+tip+y[:,:3]*[5,9,9]
    x[:,3:6]=(a*a0).as_rotvec()
    x[:,6:11]+=y[:,6:11]*[.1,.08,.12,.1,.15]
    for i in [11,15,19,24]:
        x[:,i:i+4]+=y[:,11:]*[.08,.06,.15,.15]
    return control(x)

def cost(s,k,f):
    n=len(s)
    r=Rot.from_quat(s[:,3:7],scalar_first=True)
    a=(rr[0].inv()*r).as_rotvec(degrees=True)
    b=(rr[:n].inv()*r).magnitude()*57.296
    t=(s[:,:3]-p[:n])@rr[0].as_matrix()*1e3
    e=np.linalg.norm(k-human[:n],axis=2)*1e3
    h=e.mean(axis=1)
    tip=e[:,tips].mean(axis=1)
    ff=f[:,6:]
    c=np.minimum(ff[:,0],ff[:,1:].sum(1))
    err=np.linalg.norm(t,axis=1)
    loss=(np.maximum(h-34,0)+1.4*np.maximum(tip-23,0)+.1*tip+.15*err+.3*np.maximum(b-21,0))
    l=loss[9:].mean()+.2*loss[9:].max()+.18*b[17:].mean()+.2*err[18:].mean()
    l-=1.5*np.minimum(3,c[15:]).mean()+.7*np.minimum(2,ff[15:,:5]).sum(1).mean()
    l+=.4*np.abs(a[-3:,1:]).mean()+.15*b[-1]
    return l

def evaluate(z):
    return cost(*sim(initial,commands(z)))+.5*np.mean(z*z)

def run():
    name=sys.argv[1]
    start=np.zeros(60) if len(sys.argv)<3 else np.load(sys.argv[2])
    if not start.any():start[[33,48]]=[-1,-1.5]
    es=cma.CMAEvolutionStrategy(start,float(sys.argv[3]) if len(sys.argv)>3 else .85,dict(popsize=20,verbose=-9,seed=231))
    tic=time.time()
    with Pool(5) as pool:
        for iteration in range(200):
            z=es.ask()
            score=pool.map(evaluate,z)
            es.tell(z,score)
            if iteration%5==0:
                u=commands(es.best.x)
                s,k,f=sim(initial,u)
                np.save(name,es.best.x)
                print(iteration,round(time.time()-tic,2),round(es.sigma,3),round(np.mean(score),2),round(es.best.f,2))
                show(s,k,f,9)
    np.save(name,es.best.x)

if __name__=='__main__':run()
