from build import *
from audit import unpack

def align(x,tool,ang,ref):
    pts=fk(x)
    sample=np.array([[.14,.04,0],[.14,-.04,0],[-.10,.03,0],[-.05,-.04,0],[.03,0,0]])
    origin=tool.copy()
    rotation=ang
    X=np.vstack([pts,sample])
    Y=np.vstack([ref,tool+ang.apply(sample)])
    weight=np.r_[np.ones(21),[6]*5]
    weight[tips]=24
    for it in range(10):
        err=np.linalg.norm(Y-(origin+rotation.apply(X)),axis=1)
        w=weight/(.006+err)
        w[21:]=weight[21:]/.030
        w=w/w.sum()
        rot0=Rot.align_vectors(Y-w@Y,X-w@X,w)[0]
        delta=(rot0*ang.inv()).as_rotvec()
        rotation=Rot.from_rotvec(delta*min(1,.32/np.linalg.norm(delta)))*ang
        origin=w@Y-rotation.apply(w@X)
    return world(x,origin,rotation)
def newleft():
    target=refs[0].copy()
    target[:,:,2]=np.maximum(target[:,:,2],.769)
    u=(ramp(16,24)*ramp(98,92))[:,None]
    target[:,4,0]=np.minimum(target[:,4,0],-.056)
    target[:,4,1]=np.minimum(target[:,4,1],-.107)
    target[:,4,2]=np.maximum(target[:,4,2],.866*u[:,0])
    target[:,8,0]=np.minimum(target[:,8,0],-.092)
    target[:,[12,16,20],1]=np.minimum(target[:,[12,16,20],1],-.137*u+.2*(1-u))
    target[:,[1,2,5,6,7,9,10,11],0]-=.010*u
    r=ramp(88,96)*ramp(110,102)
    target[:,:,0]-=r[:,None]*.014
    target[:,[4,12,16,20],1]-=.011*r[:,None]
    return follow(0,target)
def create(x,delta,start):
    right=handpath(x,start)
    new=np.array([align(x,p[i],a[i],refs[1][i]) for i in frames])
    right=blend(right,new,ramp(28,37)*ramp(95,87))
    u=ramp(16,20)*ramp(27,22)
    right[:,:3]+=u[:,None]*[.009,-.012,.001]
    right[:,:3]+=ramp(34,44)[:,None]*ramp(86,81)[:,None]*[.004,-.001,.002]
    right[:,:3]+=ramp(91,96)[:,None]*ramp(104,101)[:,None]*[.008,-.01,-.006]
    opened=x[6:].copy()
    opened[[0,1,2,3,4]]+=[0,-.28,0,0,.12]
    opened[[5,9,13,18]]-=.098
    opened[[7,11,15,20]]-=.065
    closed=np.clip(x[6:]+delta,*model.actuator_ctrlrange[22:].T)
    right[:,7:]=opened+(closed-opened)*(ramp(23,27)*ramp(97,93))[:,None]
    target=refs[1].copy()
    target[:,:,2]=np.maximum(target[:,:,2],.767)
    target[:,4,2]+=ramp(10,17)*ramp(23,19)*.015
    target[100:107,4,2]=np.maximum(target[100:107,4,2],.808)
    free=follow(1,target)
    return blend(free,right,ramp(17,23)*ramp(105,99))
def make():
    x=grip(-105)
    delta=forces(x,13,(.48,.2,.07,.25),(1.1,2.3,0,-.5,-1.5))
    start=setup(x)
    r=create(x,delta,start)
    return trajectory(np.column_stack([newleft(),r]))
def compact(state):
    pts=[]
    for row in state:
        data.qpos[:]=row
        mj.mj_kinematics(model,data)
        pts.append(data.xpos[np.array(bodies)])
    diff=(np.array(pts)-np.stack(refs,1))*1000
    err=np.linalg.norm(diff,axis=-1)
    return np.column_stack([err.mean(-1),err[:,:,tips].mean(-1),np.linalg.norm(state[:,:3]-p,axis=1)*1000,(rot(state[:,3:7])*a.inv()).magnitude()*57.3,(rot(state[:,10:14])*b.inv()).magnitude()*57.3])
def summary(states):
    err=np.array([compact(s) for s in states])
    for i,row in enumerate(err):
        print(i,'peak',np.rint(row.max(0)).astype(int),'at',row.argmax(0),'tool',np.rint(row[30:101:10,4]).astype(int))
    for i in [18,21,23,26,29,34,38,42,46,50,55,60,70,80,85,90,95,100,105]:
        print(i,np.rint(err[:,i].mean(0)).astype(int),np.rint(err[:,i].max(0)).astype(int))
if __name__=='__main__':
    pos=make()
    v,e=feed(pos)
    cmd=controls(pos,v,e)
    np.savez(base/'track.npz',pos=pos,cmd=cmd,v=v)
    state=simulate_plan(pos,cmd)
    summary([state])
    report(state)
