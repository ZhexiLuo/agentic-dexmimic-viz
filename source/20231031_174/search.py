from refine import *
import sys,time
from scipy.interpolate import interp1d

def baseline():
    track=np.load(base/'v3.npz')
    pos=track['pos'][::10].copy()
    x=grip(-105)
    start=setup(x)
    return pos,start,x

def path(x,start,existing,alpha=.3,extra=.0,zoff=.0):
    old=handpath(x,start)
    new=old.copy()
    for i in range(31,94):
        new[i]=align(x,p[i],a[i],refs[1][i])
    q=blend(old,new,alpha*ramp(31,37)*ramp(94,86))
    u=ramp(17,21)*ramp(26,22)
    q[:,:3]+=u[:,None]*[.004,-.010,.001]
    q[:,:3]+=ramp(32,41)[:,None]*ramp(89,82)[:,None]*[extra,0,zoff]
    q[:,:3]+=ramp(90,96)[:,None]*ramp(104,101)[:,None]*[.006,-.008,-.009]
    delta=forces(x,14,(.50,.18,.04,.28),(1.4,2.5,-.1,-.6,-1.8))
    opened=x[6:].copy()
    opened[[0,1,2,3,4]]+=[0,-.28,0,0,.12]
    opened[[5,9,13,18]]-=.098
    opened[[7,11,15,20]]-=.065
    closed=np.clip(x[6:]+delta,*model.actuator_ctrlrange[22:].T)
    q[:,7:]=opened+(closed-opened)*(ramp(23,27)*ramp(97,93))[:,None]
    r=blend(existing[:,29:],q,ramp(18,23)*ramp(104,99))
    return np.column_stack([existing[:,:29],r])

def trial(params):
    tx,ty,fy,shift,alpha,extra,zoff=params
    existing,start,prev=baseline()
    x=grip(tx,ty,-6,fy,-6,-7,.051,shift)
    q=path(x,start,existing,alpha,extra,zoff)
    pos=trajectory(q)
    v,e=feed(pos)
    cmd=controls(pos,v,e)
    state=simulate_plan(pos,cmd)
    errors=compact(state)
    peak=errors[24:103].max(0)
    cost=np.maximum(0,errors[24:103]/np.array([40,40,30,30,47,30,30])-1)
    score=cost.max()+cost.mean()*6
    print('score',round(score,3),params, np.rint(peak).astype(int), np.rint(errors[40:101:10,4]).astype(int),flush=True)
    return score,q,pos,v,cmd,state
if __name__=='__main__':
    best=1000
    for par in [(-105,49,13,0,.28,.002,.003),(-101,48,13,3,.15,.005,.002),(-98,47,14,5,.1,.003,.003),(-96,46,14,7,0,.002,0),(-102,49,13,7,0,.005,.002),(-105,49,13,5,.25,.005,.002),(-98,48,13,9,.25,.003,.002),(-103,48,14,8,.25,.004,.001),(-95,45,14,10,.15,.003,.0),(-97,46,14,12,.2,0,.002),(-100,49,14,12,.15,.003,.002),(-105,49,13,10,.15,.003,.001)]:
        score,q,pos,v,cmd,state=trial(par)
        if score<best:
            best=score
            np.savez(base/'best.npz',q=q,pos=pos,cmd=cmd,v=v,state=state,params=par)

