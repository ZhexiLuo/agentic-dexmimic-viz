from search import *
def score(z):
    s,k,f=sim(initial,commands(z)[:211])
    r=Rot.from_quat(s[:,3:7],scalar_first=True)
    a=(rr[0].inv()*r).as_rotvec(degrees=True)
    ang=a[:,0]
    hand=np.linalg.norm(k-human[:len(k)],axis=2)*1000
    err=(s[:,:3]-p[:len(s)])@rr[0].as_matrix()*1000
    rel=(k[:,tips]-s[:,None,:3])@r.as_matrix()*1e3
    pl=rel[:,1:]
    wraps=np.minimum(np.maximum(0,-pl[:,:,2]+2),14)*np.clip((pl[:,:,1]+30)/15,0,1)
    c=np.minimum(f[:,6],f[:,7:11].sum(axis=1))
    loss=np.abs(ang[16:]+[13,24,36,48,60,60])
    l=loss.mean()+.5*loss[-1]+np.mean(np.abs(a[16:,1:]))+.25*np.mean(np.abs(err[15:]))
    l+=.6*np.maximum(0,hand[:,tips].mean(axis=1)-24).max()+.4*np.maximum(0,hand.mean(axis=1)-34).max()
    l-=2*np.clip(c[14:],0,3).mean()+.85*wraps[14:].sum(axis=1).mean()
    l+=.03*np.maximum(f-10,0).max()+.5*np.mean(z*z)
    return l

def run2():
    name=sys.argv[1]
    start=np.zeros(60) if len(sys.argv)<3 else np.load(sys.argv[2])
    if not start.any():start[[33,48]]=[-.7,-1.5]
    es=cma.CMAEvolutionStrategy(start,float(sys.argv[3]) if len(sys.argv)>3 else .6,dict(popsize=20,verbose=-9,seed=int(time.time())))
    tic=time.time()
    with Pool(5) as pool:
        for i in range(180):
            z=es.ask()
            scores=pool.map(score,z)
            es.tell(z,scores)
            if i%10==0:
                s,k,f=sim(initial,commands(es.best.x))
                np.save(name,es.best.x)
                a=(rr[0].inv()*Rot.from_quat(s[12:26,3:7],scalar_first=True)).as_rotvec(degrees=True)
                print(i,round(time.time()-tic,2),round(es.sigma,3),round(np.mean(scores),2),round(es.best.f,2),a[:,0].round().astype(int),f[20,6:].round(1))
    np.save(name,es.best.x)

if __name__=='__main__':run2()
