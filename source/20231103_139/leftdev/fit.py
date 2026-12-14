import numpy as np
import os
import h2r_io
import mujoco as mj
from scipy.spatial.transform import Rotation as R
from scipy.optimize import lsq_linear
from pathlib import Path
from time import perf_counter

task=h2r_io.load_task(os.environ['T'])
m=mj.MjModel.from_xml_path(str(task.scene_xml))
d=mj.MjData(m)
p,o=task.demo.part_pose('target')
r=R.from_quat(o,scalar_first=True)
J=task.demo.hands['left'].joints_m[:,[0,13,14,15,16,1,2,3,17,4,5,6,18,10,11,12,19,7,8,9,20]]
Jlocal=np.einsum('ijk,ikl->ijl',J-p[:,None],r.as_matrix())
ids=np.array([m.body('left_wrist_carriage').id]+[m.body('left_'+f+'_'+b).id for f in ['thumb','index','middle','ring','pinky'] for b in (['MC','PP','DP','fingertip'] if f=='thumb' else ['PP','MP','DP','fingertip'])])
tipp=np.arange(4,21,4)
palm=[0,5,9,13,17]
zeros=np.array([0,0,0,1,0,0,0,1.0,0,.25,0,.4,*[.55,0,.75,.45]*3,.12,.55,0,.75,.45])
low,high=m.actuator_ctrlrange[:22].T
d.qpos[43:46]=[1,1,1]
d.qpos[:3]=[-.5,0,.3]
m.geom_margin[:]=0.0008
m.opt.disableflags|=mj.mjtDisableBit.mjDSBL_MULTICCD
leftb=m.body('left_wrist_carriage').id
mids=m.geom_bodyid
def quat(rot):return rot.as_quat(scalar_first=True)
def rot(q):return R.from_quat(q,scalar_first=True)
def fk(q):
    d.qpos[14:43]=q
    mj.mj_kinematics(m,d)
    mj.mj_comPos(m,d)
    mj.mj_camlight(m,d)
    mj.mj_fwdPosition(m,d)
    return d.xpos[ids]
def world(q,pp,rr):
    return np.r_[rr.apply(q[:3])+pp,quat(rr*rot(q[3:7])),q[7:]]
def local(q,pp,rr):
    return np.r_[rr.inv().apply(q[:3]-pp),quat(rr.inv()*rot(q[3:7])),q[7:]]
def align(q,target):
    x=fk(q)[palm]
    y=target[palm]
    delta=R.align_vectors(y-y.mean(0),x-x.mean(0))[0]
    return world(q,y.mean(0)-delta.apply(x.mean(0)),delta)
def jac(id,x):
    j=np.empty((3,m.nv))
    mj.mj_jac(m,d,j,None,x,id)
    return j[:,12:40]
def contacts():
    for c in d.contact:
        b1,b2=mids[c.geom]
        if max(b1,b2)<leftb or b1>ids[-1]:continue
        yield c,b1,b2
def solve(q,target,n=20,reg=0.005,tips=2.0,verbose=False,cost=6,margin=.001,wrist=0.12,bias=0.003):
    prior=q.copy()
    weights=np.ones((21,1))
    weights[tipp]=tips
    W=np.diag(np.r_[np.full(3,reg*14),np.full(3,reg*1.7),np.full(22,reg)])
    B=np.diag(np.r_[np.full(3,0),np.full(3,0),np.full(22,bias)])
    for k in range(n):
        X=fk(q)
        jacobian=np.array([jac(b,x) for b,x in zip(ids,X)])
        ctrl=np.empty(3)
        mj.mju_subQuat(ctrl,prior[3:7],q[3:7])
        A=[(jacobian*weights[:,:,None]).reshape(-1,28),W,B]
        y=[((target-X)*weights).flatten(),W@np.r_[prior[:3]-q[:3],ctrl,prior[7:]-q[7:]],B@np.r_[np.zeros(6),zeros[7:]-q[7:]]]
        for c,b1,b2 in contacts():
            if c.dist>margin:continue
            A.append((c.frame[:3]@(jac(b2,c.pos)-jac(b1,c.pos)))[None]*cost)
            y.append(np.array([margin-c.dist])*cost)
        A=np.concatenate(A)
        y=np.concatenate(y)
        scale=max(.005,.028*(1-k/n))
        regd=np.diag([0.05]*3+[scale*2]*3+[scale]*22)
        l=np.r_[np.full(3,-.025),np.full(3,-.27),np.maximum(low-q[7:],-.4)]
        h=np.r_[np.full(3,.025),np.full(3,.27),np.minimum(high-q[7:],.4)]
        step=lsq_linear(np.vstack([A,regd]),np.r_[y,np.zeros(28)],(l,h),method='bvls',tol=1e-5).x
        vel=np.zeros(m.nv)
        vel[12:40]=step
        mj.mj_integratePos(m,d.qpos,vel,.7)
        q=d.qpos[14:43].copy()
    if verbose:describe(q,target)
    return q
def describe(q,target,frame=0):
    X=fk(q)
    err=np.linalg.norm(target-X,axis=1)*1000
    print('errors',np.round([err.mean(),err[tipp].mean()],1),np.round(err[tipp],1))
    print('q',np.round(local(q,p[frame],r[frame]),3))
    print('pred/ref',np.round(np.c_[X-p[frame],target-p[frame]].reshape(-1,3)@r[frame].as_matrix()*1000).astype(int).reshape(-1,6))
    print('contacts',[(m.geom(c.geom1).name,m.geom(c.geom2).name,round(c.dist*1000,1)) for c,_,_ in contacts() if c.dist<.0008 and min(c.geom)<m.body(leftb+1).geomadr[0]])
def grasp():
    target=p[0]+Jlocal[45:100].mean(0)@r[0].as_matrix().T
    q=align(zeros,target)
    print('initial')
    describe(q,target)
    q=solve(q,target,50,verbose=True)
    for k in [0,12,22,25,30,31,35]:
        q=solve(align(zeros,J[k]),J[k],30,verbose=k in [0,31])
if __name__=='__main__':grasp()
