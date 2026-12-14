from turn import *
import json,copy
trial=next(Path('leftdev').glob('*trial/rollouts/left-sim-dr'))
def scene(i):
    model=copy.copy(sm)
    phys=np.load(trial/'effective_physics.npz')
    for name in ['body_mass','body_inertia','body_ipos']:
        getattr(model,name)[:]=phys[name][i,np.r_[0,1,37:71]]
    for name in ['dof_damping','dof_frictionloss','dof_armature']:
        getattr(model,name)[6:]=phys[name][i,-28:]
    model.geom_friction[:2]=phys['geom_friction'][i,0]
    model.geom_friction[2:11]=phys['geom_friction'][i,2]
    model.geom_friction[11:]=phys['geom_friction'][i,-1]
    model.actuator_gainprm[:,0]=phys['kp'][i,-22:]
    model.actuator_biasprm[:,1]=-phys['kp'][i,-22:]
    model.actuator_biasprm[:,2]=-phys['kd'][i,-22:]
    data=mj.MjData(model)
    mj.mj_setConst(model,data)
    info=json.loads((trial/f"seed-{100+i}"/'randomization.json').read_text())
    bias=np.array([info['observation_bias']['finger_joint_rad'][model.joint(j).name] for j in range(2,24)])
    delay=np.array([a['delivery_tick'] for a in info['action_delays']])
    inds=np.maximum.accumulate(np.where(delay==np.arange(len(delay)),np.arange(len(delay)),np.arange(len(delay))-5)).clip(-1)+1
    return model,data,phys['pose_servo_gains'][i,1],bias,inds

scenes=[scene(i) for i in range(5)]

def dr(u,i):
    model,data,g,bias,inds=scenes[i]
    controls=np.vstack([initial,u])[inds[:len(u)]]
    controls[:,7:]-=bias
    return sim(initial,controls,g,model,data)

def evaluate_motion(out):
    s,k,f=out
    n=len(k)
    r=Rot.from_quat(s[:,3:7],scalar_first=True)
    a=(rr[0].inv()*r).as_rotvec(degrees=True)
    b=(rr[:n].inv()*r).magnitude()*57.296
    e=np.linalg.norm(k-human[:n],axis=2)*1000
    tip=e[:,tips].mean(1)
    hand=e.mean(1)
    err=np.linalg.norm(s[:,:3]-p[:n],axis=1)*1000
    ff=f[:,6:]
    c=np.minimum(ff[:,0],ff[:,1:].sum(1))
    return a,b,tip,hand,err,c

def turnloss(out):
    s,k,f=out
    a,b,tip,hand,err,c=evaluate_motion(out)
    n=len(b)
    target=np.array([-10,-22,-35,-47,-56,-56,-55,-55,-55,-55])
    loss=np.abs(a[16:,0]-target[:n-16])
    l=loss.mean()+.35*loss[-1]+.5*np.mean(np.abs(a[16:,1:]))+.3*err[15:].mean()
    l+=.7*np.maximum(0,tip-24).max()+.4*np.maximum(0,hand-34).max()+.5*np.maximum(b.max()-28,0)
    l-=1.5*np.clip(c[16:],0,3).mean()+1.5*np.clip(c[-2:],0,4).mean()
    l+=.02*np.maximum(f-10,0).max()
    return l

def evalz(inp):
    z,i=inp
    return turnloss(dr(commands(z)[:231],i))

def chk(u):
    for i in range(5):
        out=dr(u,i)
        a,b,tip,hand,err,c=evaluate_motion(out)
        print(i,a[14:28,0].round().astype(int),np.array([b.max(),tip.max(),hand.max(),err.max()]).round(1),c[18:28].round(1))

def optimize():
    name=sys.argv[1]
    start=np.load(sys.argv[2])
    es=cma.CMAEvolutionStrategy(start,float(sys.argv[3]),dict(popsize=16,verbose=-9,seed=32568))
    tic=time.time()
    with Pool(6) as pool:
        for i in range(220):
            z=es.ask()
            scores=np.array(pool.map(evalz,[(v,j) for v in z for j in range(5)],chunksize=2)).reshape(-1,5)
            av=scores.mean(1)+.25*scores.max(1)+.4*np.mean(np.square(z),axis=1)
            es.tell(z,av.tolist())
            if i%5==0:
                np.save(name,es.best.x)
                print(i,round(time.time()-tic,2),round(es.sigma,3),round(np.mean(av),2),round(es.best.f,2),scores[av.argmin()].round())
                chk(commands(es.best.x))
    np.save(name,es.best.x)

if __name__=='__main__':
    chk(commands(np.load(sys.argv[2])))
    optimize()
