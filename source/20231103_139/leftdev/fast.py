from reverse import *
import copy
sim.geom_contype[(sim.geom_bodyid>=sim.body('right_wrist_carriage').id) | (sim.geom_bodyid==1)]=0
sim.geom_conaffinity[(sim.geom_bodyid>=sim.body('right_wrist_carriage').id) | (sim.geom_bodyid==1)]=0
sim.body_contype[sim.body('right_wrist_carriage').id:]=0
sim.body_conaffinity[sim.body('right_wrist_carriage').id:]=0
sim.body_contype[1]=0
sim.body_conaffinity[1]=0
points=np.load(next(Path('..').glob('*/inputs/metric-specs/ref/surface_points.npz')))['points'][1]
def stats(out):
    n=len(out)
    obs=out[:,7:14]
    X=out[:,43:].reshape(n,21,3)
    errs=norm(X-J[:n])*1000
    err=errs.mean(1)
    tip=errs[:,tipp].mean(1)
    dp=obs[:,:3]-p[:n]
    dr=(rot(obs[:,3:])*r[:n].inv()).as_rotvec(degrees=True)
    so=norm(dr)
    surface=norm(points@(rot(obs[:,3:]).as_matrix()-r[:n].as_matrix()).transpose(0,2,1)+dp[:,None,:]).mean(1)*1000
    return np.stack([err,tip,surface,so],axis=1)
def checkpoint(params,x,a):
    return roll(x,a,**params,save=True)
def dr(k):
    if k==0:return dict(model=sim,lag=-1,seed=0)
    model=copy.copy(sim)
    rand=np.random.default_rng(k)
    uni=rand.uniform
    kp=uni(.95,1.05)
    kd=kp**.5*uni(.95,1.05)
    table=uni(.75,1.25)
    hand=uni(.75,1.25)
    for i,b in enumerate(model.geom_bodyid):
        model.geom_friction[i,0]*=table if not b else min(table,hand) if b<=2 else hand
    mult=uni(.9,1.1)
    model.body_mass[2]*=mult
    model.body_inertia[2]*=mult*uni(.85,1.15)
    model.body_ipos[2]+=uni(-.008,.008,3)
    model.dof_frictionloss[12:40]*=uni(.71,1.41,28)
    model.dof_armature[12:40]*=uni(.90,1.1,28)
    scale=uni(.95,1.05,22)
    model.actuator_gainprm[:22,0]*=scale
    model.actuator_biasprm[:22,1]*=scale
    model.actuator_biasprm[:22,2]*=scale**.5*uni(.95,1.05,22)
    return dict(model=model,kp=kp,kd=kd,seed=k,lag=-1)
def perf(out):
    score=stats(out)
    prints=[]
    for a,b in [(0,23),(23,42),(42,96),(96,110),(110,132)]:
        mp=score[a:b]
        if len(mp):
            prints.append(' '.join([f'{mp[:,j].max():2.0f}@{a+mp[:,j].argmax():2d}' for j in [1,2,3]]))
    print(' | '.join(prints))
def batch(track,n=5,save='rd',**kw):
    x,a,sm=actions(track,**kw)
    for k in range(n):
        params=dr(k)
        t=perf_counter()
        out=roll(x,a,**params)
        print(f'{k} {perf_counter()-t:.2f}',end=' ')
        perf(out)
        np.save(f'{save}{k}.npy',out)
        if not k:report(out,3,sm)
if __name__=='__main__':
    batch(rev(mode=1,dx=2,dz=-4),n=8,start=.003)
