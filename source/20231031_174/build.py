from test import *
from scipy.spatial.transform import Slerp
frames=np.arange(120)
def ramp(i,j):
    return np.clip((frames-i)/(j-i),0,1)
def smooth(x,s):
    return gaussian_filter1d(x,s,axis=0,mode='nearest')
def follow(hand,targets):
    reg=np.r_[[.7]*3,[.04]*3,[.03]*22]
    weights=np.ones(21)
    weights[tips]=3
    q=[]
    x=init(hand,targets[0])
    for i,target in enumerate(targets):
        x=fit(x,hand,target,weights,reg,40 if i==0 else 7)
        q.append(qpose(x))
    return np.array(q)
def blend(q,g,amount):
    q=q.copy()
    r=rot(q[:,3:7])
    rel=(rot(g[:,3:7])*r.inv()).as_rotvec()
    q=q*(1-amount[:,None])+g*amount[:,None]
    q[:,3:7]=quat(Rot.from_rotvec(amount[:,None]*rel)*r)
    return q
def left():
    target=refs[0].copy()
    target[:,:,2]=np.maximum(target[:,:,2],.769)
    u=(ramp(15,24)*ramp(100,92))[:,None]
    target[:,4,0]=np.minimum(target[:,4,0],-.058)
    target[:,4,1]=np.minimum(target[:,4,1],-.114)
    target[:,4,2]=np.maximum(target[:,4,2],.867*u[:,0])
    target[:,8,0]=np.minimum(target[:,8,0],-.087)
    target[:,[12,16,20],1]=np.minimum(target[:,[12,16,20],1],-.139*u+.2*(1-u))
    target[:,[12,16,20],2]+=u*.003
    target[:,[1,2,5,6,7,9,10,11],0]-=.008*u
    return follow(0,target)
def handpath(x,start):
    points=fk(x)
    pivot=points[tips].mean(0)
    objpts=np.array([[0,0,0],[.1,-.04,0],[.12,.04,0],[-.11,.03,0]])
    X=np.vstack([points, objpts])
    weight=np.r_[np.ones(21),[4]*4]
    weight[tips]=15
    w=weight/weight.sum()
    center=w@X
    poses=[]
    for i in frames:
        Y=np.vstack([refs[1][i],p[i]+a[i].apply(objpts)])
        y=w@Y
        ori=Rot.align_vectors(Y-y,X-center,weight)[0]
        origin=y-ori.apply(center)
        poses.append(world(x,origin,ori))
    q=np.array(poses)
    home=np.repeat(world(x,start[:3],rot(start[3:]))[None],120,axis=0)
    home[:,:3]+=a[0].apply(np.column_stack([-.035*ramp(27,20),-.005*ramp(25,20),.025*ramp(23,18)]))
    obj_end=np.r_[p[-1]+[0,0,-.001],start[3:]]
    home[80:]=world(x,obj_end[:3],rot(start[3:]))
    home[80:,:3]+=np.array([0,0,.032])*ramp(98,103)[80:,None]
    q=blend(home,q,ramp(28,39)*ramp(96,86))
    return q
def generate():
    x=grip(-105)
    delta=forces(x,12,(.48,.2,.07,.25),(1.1,2.3,0,-.5,-1.5))
    start=setup(x)
    r=handpath(x,start)
    opened=x[6:].copy()
    opened[[0,1,2,3,4]]+=[0,-.28,0,0,.12]
    opened[[5,9,13,18]]-=.098
    opened[[7,11,15,20]]-=.065
    closed=np.clip(x[6:]+delta,*model.actuator_ctrlrange[22:].T)
    r[:,7:]=opened+(closed-opened)*(ramp(23,27)*ramp(98,94))[:,None]
    target=refs[1].copy()
    target[:,:,2]=np.maximum(target[:,:,2],.767)
    target[:,4,2]+=ramp(10,17)*ramp(23,19)*.015
    target[100:107,4,2]=np.maximum(target[100:107,4,2],.808)
    free=follow(1,target)
    r=blend(free,r,ramp(16,23)*ramp(106,100))
    l=left()
    return np.column_stack([l,r])
def trajectory(q):
    for j in [3,32]:
        q[:,j:j+4]*=np.r_[1,np.cumprod(np.sign(np.sum(q[1:,j:j+4]*q[:-1,j:j+4],1)))][:,None]
    q=smooth(q,.92)
    time=np.arange(1191)/10
    pos=CubicSpline(frames,q)(time)
    for j in [3,32]:
        pos[:,j:j+4]=quat(rot(pos[:,j:j+4]))
    return pos
def feed(pos):
    mj.mj_resetData(model,data)
    dt=model.opt.timestep
    q0=np.tile(model.qpos0,(len(pos),1))
    q0[:,14:]=pos
    vel=np.zeros((len(pos),model.nv))
    for i in range(len(pos)-1):
        mj.mj_differentiatePos(model,vel[i],dt,q0[i],q0[i+1])
    acc=np.gradient(vel,dt,axis=0)
    effort=np.zeros_like(vel)
    for i in range(len(pos)):
        data.qpos[:]=q0[i]
        data.qvel[:]=vel[i]
        data.qacc[:]=acc[i]
        mj.mj_kinematics(model,data)
        mj.mj_comPos(model,data)
        mj.mj_comVel(model,data)
        mj.mj_rne(model,data,1,effort[i])
        effort[i]+=acc[i]*model.dof_armature
    for k in [0,1]:
        j=12+28*k
        idx=29*k
        effort[:,j+2]-=9.81*model.body_subtreemass[3+34*k]
        wrist=rot(pos[:,idx+3:idx+7])
        com=np.zeros((len(pos),3))
        for i in range(len(pos)):
            data.qpos[:]=q0[i]
            mj.mj_kinematics(model,data)
            mj.mj_comPos(model,data)
            com[i]=data.subtree_com[3+34*k]-pos[i,idx:idx+3]
        effort[:,j+3:j+6]-=wrist.inv().apply(np.cross(com,[0,0,9.81*model.body_subtreemass[3+34*k]]))
    return vel[:,12:],effort[:,12:]
def controls(pos,v,e):
    cmd=pos.copy()
    u=np.arange(len(pos))/10
    for k in [0,1]:
        j=29*k
        d=28*k
        sl=slice(j,j+3)
        ang=slice(j+3,j+7)
        cmd[:,sl]+=(62.42*v[:,d:d+3]+e[:,d:d+3])/300
        if k:cmd[:,2+j]+=.0046*np.clip((u-28)/6,0,1)*np.clip((95-u)/5,0,1)
        cmd[:,ang]=quat(rot(pos[:,ang])*Rot.from_rotvec((4.065*v[:,d+3:d+6]+e[:,d+3:d+6])/20))
        fing=slice(j+7,j+29)
        idx=slice(22*k,22*k+22)
        scale=1 if k==0 else 1-np.clip((u-17)/5,0,1)*np.clip((106-u)/5,0,1)[:,None] if False else (1-np.clip((u-18)/5,0,1)*np.clip((107-u)/5,0,1))[:,None]
        vel=v[:,d+6:d+28]
        cmd[:,fing]+=scale*(vel*(-model.actuator_biasprm[idx,2])+model.dof_frictionloss[d+18:d+40]*np.tanh(vel*3)+model.dof_armature[d+18:d+40]*np.gradient(vel,axis=0)*300)/model.actuator_gainprm[idx,0]
        cmd[:,fing]=np.clip(cmd[:,fing],*model.actuator_ctrlrange[idx].T)
        pos[:,fing]=np.clip(pos[:,fing],*model.actuator_ctrlrange[idx].T)
    return cmd
def simulate_plan(pos,cmd):
    mj.mj_resetData(model,data)
    data.qpos[14:]=pos[0]
    mj.mj_forward(model,data)
    print('init',[(ct.geom.tolist(),round(ct.dist*1000,1)) for ct in data.contact if max(ct.geom)>=50][:20])
    state=[]
    for i,action in enumerate(cmd):
        if i%10==0:state.append(data.qpos.copy())
        for k in [0,1]:
            j=14+k*29
            d=12+k*28
            u=action[k*29:k*29+29]
            data.qfrc_applied[d:d+3]=300*(u[:3]-data.qpos[j:j+3])-62.42*data.qvel[d:d+3]
            data.qfrc_applied[d+3:d+6]=20*(rot(data.qpos[j+3:j+7]).inv()*rot(u[3:7])).as_rotvec()-4.065*data.qvel[d+3:d+6]
            data.ctrl[k*22:k*22+22]=u[7:]
        mj.mj_step(model,data)
    return np.array(state)
def report(state):
    print('frame  left kp tip   right kp tip  tool dx dy dz rot    target xyz rot     RtipBias xyz    contact')
    for i,row in enumerate(state):
        data.qpos[:]=row
        mj.mj_forward(model,data)
        err=[]
        for h in range(2):
            diff=(data.xpos[bodies[h]]-refs[h][i])*1000
            dist=np.linalg.norm(diff,axis=1)
            err.extend([dist.mean(),dist[tips].mean()])
        ct=set((int(min(ct.geom)),int(max(ct.geom))) for ct in data.contact if min(ct.geom)<50 and max(ct.geom)>=50)
        if i%3==0 or max(err[1::2])>30:
            print('%3d'%i,np.round(err,1),np.rint((row[:3]-p[i])*1000).astype(int),round((rot(row[3:7])*a[i].inv()).magnitude()*57.3,1),np.rint((row[7:10]-c[i])*1000).astype(int),round((rot(row[10:14])*b[i].inv()).magnitude()*57.3,1),np.rint(diff[tips].mean(0)).astype(int),sorted(set(x[1] for x in ct)))
if __name__=='__main__':
    pos=trajectory(generate())
    v,e=feed(pos)
    cmd=controls(pos,v,e)
    np.savez(base/'track.npz',pos=pos,cmd=cmd,v=v)
    report(simulate_plan(pos,cmd))

