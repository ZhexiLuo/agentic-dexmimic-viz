from plan import *
from scipy.interpolate import CubicSpline
def grip(tx=-88,ty=49,tz=-6,fy=13,fz=-6,dy=-7,height=.051,shift=0):
    ref=local[45:78].mean(0)
    target=ref.copy()
    target[tips]=np.array([[tx,ty,tz],[-74,fy+1,fz],[-98,fy,fz],[-121,fy-1,fz],[-144,fy-1,fz]])*.001
    target[tips[1:],0]-=shift*np.array([1,.8,.6,.4])*.001
    target[tips-1]=target[tips]+np.array([[0,4,27]]+[[0,dy,25]]*4)*.001
    target[[2,6,10,14,18],2]=.042
    target[[5,9,13,17],2]=height
    weights=np.ones(21)
    weights[tips]=22
    weights[tips-1]=3
    x=init(1,target)
    reg=np.r_[[.1]*3,[.015]*3,[.007]*22]
    return fit(x,1,target,weights,reg,100)
def forces(x,f=9,shares=(.56,.18,.04,.22),zforces=(1,2,0,-.5,-1.1)):
    xyz=fk(x)
    J=np.zeros((3,model.nv))
    t=np.zeros(22)
    for i,(j,scale,z) in enumerate(zip(tips,[-1,*shares],zforces)):
        pt=xyz[j]+[0,np.sign(scale)*.004,.004]
        mj.mj_jac(model,data,J,None,pt,bodies[1][j-1])
        t+=J[:,-22:].T@[0,f*scale,z]
    return t/model.actuator_gainprm[-22:,0]
def world(x,pos,ori):
    return np.r_[pos+ori.apply(x[:3]),quat(ori*Rot.from_rotvec(x[3:6])),x[6:]]
def setup(x):
    mj.mj_resetData(model,data)
    data.qpos[14:17]=[-.4,0,1.3]
    for i in range(150):mj.mj_step(model,data)
    start=data.qpos[:7].copy()
    data.qpos[43:]=world(x,start[:3],rot(start[3:]))
    mj.mj_forward(model,data)
    return start
def simulate(x,delta,show=True,end=81):
    start=setup(x)
    if show:print('obj',start,'init contact',[(ct.geom.tolist(),round(ct.dist*1000,1)) for ct in data.contact if max(ct.geom)>104],'offset',delta)
    errors=[]
    for tick in range(end*10):
        frame=tick*.1
        u=np.clip((frame-8)/12,0,1)
        height=.105*(1-np.cos(np.pi*u))/2
        trg=start[:3]+rot(start[3:]).apply(x[:3])+[0,0,height]
        orient=rot(start[3:])*Rot.from_rotvec(x[3:6])
        data.ctrl[-22:]=x[6:]+delta*np.clip(frame/5,0,1)
        data.qfrc_applied[40:43]=1700*(trg-data.qpos[43:46])-131*data.qvel[40:43]
        data.qfrc_applied[43:46]=20*(rot(data.qpos[46:50]).inv()*orient).as_rotvec()-4.06*data.qvel[43:46]
        mj.mj_step(model,data)
        if tick%50==0:
            drift=(rot(start[3:]).inv().apply(data.qpos[:3]-start[:3]-[0,0,height])*1000)
            dang=(rot(start[3:]).inv()*rot(data.qpos[3:7])).as_rotvec()*57.3
            errors.append(np.r_[drift,dang])
            if show:print(int(frame),np.round(drift,1),np.round(dang,1),[(ct.geom.tolist(),round(ct.dist*1000,1)) for ct in data.contact if max(ct.geom)>104 and min(ct.geom)<50][:9])
            if np.linalg.norm(drift)>90:break
    return np.array(errors)
if __name__=='__main__':
    x=grip()
    inspect(x)
    simulate(x,forces(x))
    for tx in [-75,-85,-95,-105]:
        for force in (6,10,14):
            x=grip(tx)
            print(tx,force,simulate(x,forces(x,force),False)[-1])

