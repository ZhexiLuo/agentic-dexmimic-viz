from path import *
from scipy.spatial.transform import RotationSpline
from scipy.interpolate import CubicSpline
import sys

def actions(track,sig=1.4,start=.008,angacc=.0106,pacc=.0109,pvel=.208,avel=.203,fvel=1,facc=1):
    grid=np.arange(len(track))/30
    T=np.arange(1311)/300
    q=gf(track,sig,axis=0,mode='nearest')
    r=rot(q[:,3:7])
    s=RotationSpline(grid,r)
    cs=CubicSpline(grid,q)
    t=np.clip(T+start,0,grid[-1])
    a=cs(t)
    v=cs(t,1)
    acc=cs(t,2)
    a[:,:3]+=v[:,:3]*pvel+acc[:,:3]*pacc
    a[:,3:7]=quat(s(t)*R.from_rotvec(s(t,1)*avel+s(t,2)*angacc))
    a[:,7:]+=fvel*v[:,7:]*(-m.actuator_biasprm[:22,2]/m.actuator_gainprm[:22,0])+facc*acc[:,7:]*(m.dof_armature[18:40]/m.actuator_gainprm[:22,0])
    a[:,7:]=np.clip(a[:,7:],low,high)
    return q[0],a,q
sim=mj.MjModel.from_xml_path(str(task.scene_xml))
def roll(initial,a,kp=1,kd=1,lag=0,cb=None,last=131,model=sim,seed=0,checkpoint=None,cut=900,save=False):
    state=mj.MjData(model)
    state.qpos[14:43]=initial
    state.qpos[17:21]/=np.linalg.norm(state.qpos[17:21])
    state.qpos[43:46]=[1,1,1]
    state.qpos[:3]=[-.5,0,.3]
    qs=state.qpos[14:43]
    v=state.qvel[12:40]
    out=[]
    rng=np.random.default_rng(seed)
    old=[]
    delta=np.empty(3)
    offset=0
    if checkpoint is not None:
        state.qpos[:],state.qvel[:],state.qacc_warmstart[:],out=checkpoint[0],checkpoint[1],checkpoint[2],checkpoint[3].copy()
        offset=cut
    if lag<0:
        idsq=np.arange(1311)
        arrivals=np.maximum.accumulate(idsq-rng.integers(0,2,len(idsq))*5)
    for i in range(offset,last*10+1):
        if save and i==cut:
            return state.qpos.copy(),state.qvel.copy(),state.qacc_warmstart.copy(),out.copy()
        if i%10==0:
            mj.mj_kinematics(model,state)
            out.append(np.r_[state.qpos[:43],state.xpos[ids].ravel()])
        if cb:old.append(cb(i/300,qs.copy(),v.copy(),state.qpos[7:14].copy()))
        k=i-lag if lag>=0 else arrivals[i]
        u=(old if cb else a)[k] if k>=0 else initial
        mj.mju_subQuat(delta,u[3:7],qs[3:7])
        state.qfrc_applied[12:15]=300*kp*(u[:3]-qs[:3])-62.4326*kd*v[:3]
        state.qfrc_applied[15:18]=20*kp*delta-4.0714*kd*v[3:6]
        state.ctrl[:22]=u[7:]
        mj.mj_step(model,state)
    return np.array(out)
def report(out,verbose=False,want=None):
    n=len(out)
    obs=out[:,7:14]
    X=out[:,43:].reshape(n,21,3)
    errs=norm(X-J[:n])*1000
    err=errs.mean(1)
    tip=errs[:,tipp].mean(1)
    dp=obs[:,:3]-p[:n]
    dr=(rot(obs[:,3:])*r[:n].inv()).as_rotvec(degrees=True)
    yaw=(rot(obs[:,3:])*r[0].inv()).as_rotvec(degrees=True)[:,2]
    so=norm(dr)
    surface=np.sqrt(norm(dp*1e3)**2+(so*1.2)**2)
    if verbose:
        print('fr kp tip errxyz(mm) objerr(mm) objrerr(deg) yaw')
        for i in range(n):
            if i%verbose and max(tip[i]/30,surface[i]/50)<1:continue
            rounded=lambda x: ' '.join(f'{z:3.0f}' for z in x)
            tip_delta=(X[i,tipp]-J[i,tipp]).mean(0)*1000
            print(f'{i:3} {err[i]:2.0f} {tip[i]:2.0f} {rounded(tip_delta)} | {rounded(dp[i]*1000)} | {rounded(dr[i])} | {yaw[i]:3.0f}',end=' ')
            if want is not None:
                print(rounded((out[i,14:17]-want[i,:3])*1000),rounded((rot(out[i,17:21])*rot(want[i,3:7]).inv()).as_rotvec(degrees=True)),end='')
            print()
    print('max',*[f'{x.max():4.1f}@{x.argmax()}' for x in [err,tip,surface,so]],'means',np.round([x.mean() for x in [err,tip,surface,so]],1),'syaw',np.round(yaw[30:130:10]).astype(int))
    return tip,surface,so,dp,dr,X
if __name__=='__main__':
    track=np.load('seed.npy')
    x,a,sm=actions(track)
    out=roll(x,a,lag=-1)
    report(out,2,sm)
    np.save('sim.npy',out)
