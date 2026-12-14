from short import *
from functools import partial
import time

def init_problem(id,first=125,stop=148):
    global envlist,starts,firstf,stopf,ps,u,orig,frame_mask
    firstf,stopf=first,stop
    envlist=list(envs(id))
    S=load_run(id)
    starts=[start(s,first) for s in S]
    ps,u=get(id)
    frame_mask=slice(first*10,(stop+1)*10)
    orig=ps[frame_mask]

def errors(s):
    y=np.empty((len(s),21,3))
    for j in range(len(s)):
        d.qpos[:]=s[j]
        mj.mj_kinematics(m,d)
        y[j]=d.xpos[ids]
    sl=slice(firstf,stopf+1)
    e=np.linalg.norm(y-ref[sl],axis=2)
    diff=loc[sl]*rot(s)*r[0].inv()*base
    off=loc[sl].apply(s[:,:3]-x[sl])*1000
    de=pts@(diff.as_matrix()-np.eye(3)).transpose(0,2,1)+off[:,None,:]
    return np.c_[e.mean(1)/.04,e[:,T].mean(1)/.03,np.linalg.norm(de,axis=2).mean(1)/50,diff.magnitude()/(np.pi/6)]
def evaluate(v):
    return np.stack([errors(shortsim(e,s,v,firstf,stopf)) for e,s in zip(envlist,starts)])
def prepare():
    global weights,basis,t,dq1,dq2,dq3,dq4,initfeed,ctrl,root
    t=np.arange(firstf*10,(stopf+1)*10)/10
    root=CubicSpline(np.arange(161),x)(t)
    ctrl=PchipInterpolator(np.arange(1601)/10,u[:,7:])
    initfeed=feed(orig)
    weights=CubicSpline([125,128,133,136,139,142,145,148],np.eye(8),bc_type='clamped')(t)[:,2:6]
    weights[t<=128]=0
    weights*=smoothstep((t-128)/2)[:,None]*smoothstep((145-t)/2)[:,None]
    basis=np.stack([smoothstep((t-127)/5)*smoothstep((140-t)/3),smoothstep((t-134)/4)*smoothstep((145-t)/3)],1)
    dq1=slide(0,1)
    dq2=slide(1,0)
    dq3=slide(0,0,1)
    dq4=slide(0,0,0,1)

def proposal(z):
    z=z.reshape(2,-1)
    wrist=z[:,:12].reshape(4,6)*[4,4,6,6,7,5]
    delta=weights@wrist
    R=Rot.from_rotvec(delta[:,3:]*.01)
    adj=orig.copy()
    adj[:,:3]=root+R.apply(orig[:,:3]-root)+delta[:,:3]*.001
    adj[:,3:7]=(R*rot(orig)).as_quat(scalar_first=True)
    w=feed(adj)
    v=u[frame_mask].copy()
    v[:,:3]+=w[:,:3]-initfeed[:,:3]
    v[:,3:7]=(rot(w)*rot(initfeed).inv()*rot(v)).as_quat(scalar_first=True)
    change=basis@z[:,12:]
    tt=t-change[:,0]*1.3
    q=ctrl(tt)
    q[:,:5]=ctrl(tt-change[:,1]*.9)[:,:5]
    q+=change[:,2:6]@np.stack([dq1*3,dq2*3,dq3*3,dq4*2])
    q+=change[:,6,None]*np.r_[[0]*5,[.015,0,-.025,0]*3,[0,.015,0,-.025,0]]
    q+=change[:,7,None]*np.r_[[0,0,0,0,.12],[0]*17]
    v[:,7:]=np.clip(q,lo,hi)
    out=u.copy()
    out[frame_mask]=v
    return adj,out

def fitness(z):
    adj,v=proposal(z)
    a=evaluate(v)
    peak=a[:,4:].max(axis=0)
    val=(np.maximum(peak-.943,0)**2).sum()+.32*(np.maximum(a[:,4:]-.943,0)**2).sum()+.9*max(peak.max()-.943,0)**2+.00004*(z@z)
    return val,np.max(a,axis=(0,1)),np.argmax(peak,axis=0)+firstf+4

def tune(src,dest,gen=36):
    init_problem(src)
    prepare()
    starttime=time.time()
    rng=np.random.default_rng(221)
    mean=np.zeros(40)
    cov=np.eye(40)*.14
    best=1e6
    top=mean.copy()
    print('init',fitness(top),flush=True)
    with mp.Pool(7) as pool:
        for i in range(gen):
            pop=rng.multivariate_normal(mean,cov,42)
            pop[:2]=[top,mean]
            scores=pool.map(fitness,pop,chunksize=1)
            ranking=np.argsort([s[0] for s in scores])
            winner=ranking[0]
            if scores[winner][0]<best:
                best=scores[winner][0]
                top=pop[winner].copy()
                adj,out=proposal(top)
                hand=ps.copy()
                hand[frame_mask]=adj
                np.savez('best'+dest,ps=hand,u=out,z=top,err=evaluate(out))
            elite=pop[ranking[:9]]
            mean=elite.mean(0)
            cov=.7*cov+.265*np.cov(elite.T)+np.eye(40)*.000085
            print(i,round(time.time()-starttime,1),round(best,5),scores[winner][1].round(3),scores[winner][2],flush=True)
if __name__=='__main__':tune(*sys.argv[1:])
