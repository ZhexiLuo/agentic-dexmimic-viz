from iter import *
from scipy.interpolate import PchipInterpolator
def late(src,params):
    lag,roll,pitch,drop,side,twist=params
    ps,u=get(src)
    t=np.arange(161)
    tt=np.arange(1601)/10
    w=smoothstep((t-126)/8)*smoothstep((144-t)/5)
    extra=smoothstep((t-136)/3)*smoothstep((145-t)/4)
    z=w[:,None]*[side,-3,drop,8,8,2]+extra[:,None]*[1,0,2,twist,pitch,0]
    ps,u=apply_mod(ps,u,z)
    time=tt-lag*smoothstep((tt-134)/3)*smoothstep((150-tt)/7)
    u[:,7:]=PchipInterpolator(tt,u[:,7:])(time)
    return mod(ps,u,slide(0,roll),130,136,140,144)
def simulate_from(ps,u,start,save=False):
    first=start[0]
    mj.mj_resetData(m,d)
    d.qpos[:]=start[1]
    d.qvel[:]=start[2]
    d.qacc_warmstart[:]=start[3]
    rel=np.zeros(3)
    err=[]
    tool=[]
    for i in range(first,1461):
        if i%10==0:
            j=i//10
            mj.mj_kinematics(m,d)
            e=np.linalg.norm(d.xpos[ids]-ref[j],axis=1)*1e3
            diff=loc[j]*rot(d.qpos)*r[0].inv()*base
            off=loc[j].apply(d.qpos[:3]-x[j])*1000
            surf=np.linalg.norm(diff.apply(pts)+off-pts,axis=1).mean()
            err.append([e.mean(),e[T].mean(),surf,diff.magnitude()*57.3])
            tool.append(d.qpos[:7].copy())
        target=u[i]
        mj.mju_subQuat(rel,target[3:7],d.qpos[-26:-22])
        d.qfrc_applied[-28:-25]=300*(target[:3]-d.qpos[-29:-26])-62.413*d.qvel[-28:-25]
        d.qfrc_applied[-25:-22]=20*rel-4.062*d.qvel[-25:-22]
        d.ctrl[-22:]=target[7:]
        mj.mj_step(m,d)
    return np.array(err),np.array(tool)
def baseline(id):
    ps,u=get(id)
    s=sim(ps[0],u[:1250])
    return 1250,d.qpos.copy(),d.qvel.copy(),d.qacc_warmstart.copy()
def assess(params):
    ps,u=late('e7',params)
    err,tool=simulate_from(ps,u,initial)
    a=err/[40,30,50,30]
    val=np.mean(a**16)**(1/16)+a.max()*.6
    return val,params,err.max(0),err.argmax(0)+125
def tune():
    global initial
    initial=baseline('e7')
    rng=np.random.default_rng(888)
    center=np.array([2,0,-15,-8,-3,12])
    std=np.array([1.1,1.7,10,4,5,9])
    with mp.Pool(6) as pool:
        for i in range(7):
            jobs=rng.normal(center,std,(26,6))
            jobs[0]=center
            vals=sorted(pool.map(assess,jobs),key=lambda v:v[0])
            elite=np.array([v[1] for v in vals[:7]])
            center=elite.mean(0)
            std=.5*std+.5*elite.std(0)
            print(i,vals[0],flush=True)
            np.save('latebest',vals[0][1])
if __name__=='__main__':tune()
