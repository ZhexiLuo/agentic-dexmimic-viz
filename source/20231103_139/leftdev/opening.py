from measure import *
from scipy.spatial.transform import Rotation as R
def blend_pose(q1,q2,w):
    q=blend(q1,q2,w)
    q[3:7]=quat(rot(q1[3:7])*((rot(q1[3:7]).inv()*rot(q2[3:7]))**w))
    return q
base=np.load('v0_0.npy')
orig=base[96]
initlocal=local(orig[14:43],orig[7:10],rot(orig[10:14]))
tail=np.array([local(t,pos,ori) for t,pos,ori in zip(new,pp,rr)])
exitqs=np.load('extraction.npy')
grip=tail[80]
d0=rr[96].inv().apply(orig[7:10]-pp[96])
r0=rr[96].inv()*rot(orig[10:14])
def objpose(q,delta):
    return world(q,np.array(delta[:3])*.001,R.from_rotvec(delta[3:],degrees=True))
def corrected(v):
    pos1=np.array(v[:6])
    pos2=np.array(v[6:12])
    t1,t2,t3=v[12:15]
    offset=v[15:18]
    move=v[18:21]
    vthumb=v[21:]
    tr=new.copy()
    grip1=objpose(initlocal,pos1)
    grip2=objpose(initlocal,pos2)
    seq=[(82,tail[82]),(87,tail[87]),(94,grip1),(99,grip2)]
    for i,q in enumerate(exitqs):
        u=q.copy()
        u[:3]+=np.array(offset)*.001
        u[7:10]+=np.array(vthumb)
        if i>2:u[:3]+=np.array(move)*.001
        seq.append(([101,103,105+t1,107+t1,109+t2,110+t2,112+t3][i],objpose(u,pos2)))
    seq.extend([(115,tail[115]),(117,tail[117]),(120,tail[120])])
    tt=curve(seq)
    for i in range(88,117):
        tr[i]=world(tt[i],pp[i],rr[i])
    return tr
def objective2(out):
    raw=stats(out)[85:]
    errs=raw/np.array([40,30,50,30])
    worst=errs.max(0)
    score=worst.max()+.17*worst.mean()+.35*(errs**3).mean()**(1/3)
    score+=.7*np.maximum(errs-.91,0).mean()
    return score
def propose(x,y,z,tilt,theta,off=(0,0,0),move=(0,0,0),dt=(0,0,0)):
    return np.r_[x,y,z,0,tilt,theta,x,y,z,0,tilt,theta,dt,off,move,[0,0,0]]
def test3():
    trials=[Trial(k,x,a,cut=790) for k in [0,2]]
    print('initial pose',d0,r0.as_rotvec(degrees=True),initlocal)
    for j,v in enumerate([
        propose(-6,-4,-4,7,4),propose(-6,-4,-4,7,4,(-3,4,-3)),
        propose(-6,-4,-4,5,2,(-3,7,-3),(-1,4,1)),
        propose(-4,-6,-4,5,2,(-3,7,-3),(-1,4,1),(.6,.5,.3)),
        propose(0,-12,-6,6,5,(-4,3,-1),(1,1,1),(.6,.3,.1)),
        propose(0,-15,-7,6,8,(-5,8,0),(3,4,0),(.6,.3,.1)),
        propose(1,-8,-6,6,10,(-4,6,0),(3,-2,0),(1,1,.5)),
        propose(6,-10,-6,6,10,(0,8,0),(3,2,0),(.3,.4,.8)),
    ]):
        _,act,sm=build(corrected(v))
        for k,tt in enumerate(trials):
            out=tt(act)
            print('res',j,k,round(objective2(out),2),end=' ');perf(out)
            np.save(f'op{j}_{k}.npy',out)
            if k==0 and j==0:
                look(out,100,116,2)
                report(out,4,sm)
if __name__=='__main__':test3()
