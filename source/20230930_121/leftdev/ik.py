import os
from pathlib import Path
import h2r_io
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import lsq_linear
from scipy.ndimage import gaussian_filter1d

workspace=Path(os.environ['W'])
task=Path(os.environ['T'])
model=mj.MjModel.from_xml_path(str(task/'scene.xml'))
data=mj.MjData(model)
demo=h2r_io.load_task(task).demo
target=demo.hands['left'].joints_m[:,[0,13,14,15,16,1,2,3,17,4,5,6,18,10,11,12,19,7,8,9,20]]
obj=np.concatenate([np.column_stack(demo.part_pose(k)) for k in ('tool','target')],axis=1)
body=[4,6,8,9,11,13,14,15,17,19,20,21,23,25,26,27,29,32,33,34,36]
tips=np.arange(4,21,4)
lo,hi=model.jnt_range[3:25].T
model.geom_margin[:52]=0.007
model.geom_margin[52:106]=0.001
data.qpos[43:46]=[1,1,1]
jac=np.zeros((21,3,model.nv))
temp=np.zeros((3,model.nv))
weights=np.ones((21,1))
weights[tips]=2.3
default=np.array([0.65,0,.1,0,.1]+[0.2,0.,.3,.2]*3+[.1,.2,0.,.3,.2])
rng=slice(12,40)
def contacts(q,i,alt=False):
    data.qpos[14:43]=q
    data.qpos[:7]=obj[i,:7]
    data.qpos[7:14]=obj[i if alt else 0,7:14]
    mj.mj_kinematics(model,data)
    mj.mj_comPos(model,data)
    mj.mj_camlight(model,data)
    mj.mj_fwdPosition(model,data)
    for c in data.contact:
        a,b=model.geom_bodyid[c.geom]
        if max(a,b)<3 or max(a,b)>36 or (alt and min(a,b)!=2):
            continue
        yield c,a,b

def solve(q,i,prior,steps):
    for k in range(steps):
        cn=[]
        vals=[]
        for alt in [False,True]:
            for c,a,b in contacts(q,i,alt):
                mind=min(a,b)
                bound=[.003,.006,.002 if alt else .004][mind] if mind<3 else .0002
                if c.dist>bound+.0003:
                    continue
                row=np.zeros(28)
                for j,s in [(a,-1),(b,1)]:
                    if j<3:
                        continue
                    mj.mj_jac(model,data,temp,None,c.pos,j)
                    row+=s*(c.frame[:3]@temp[:,rng])
                w=8 if alt else 14
                cn.append(w*row)
                vals.append(w*(bound-c.dist))
        for j,id in enumerate(body):
            mj.mj_jacBody(model,data,jac[j],None,id)
        A=(weights[:,:,None]*jac[:,:,rng]).reshape(-1,28)
        b=((target[i]-data.xpos[body])*weights).ravel()
        pd=np.empty(28)
        pd[:3]=prior[:3]-q[:3]
        mj.mju_subQuat(pd[3:6],prior[3:7],q[3:7])
        pd[6:]=prior[7:]-q[7:]
        reg=np.r_[[1]*3,[0.075]*3,[0.014]*22]
        damp=np.r_[[1.0]*3,[0.05]*3,[0.016]*22]
        A=np.vstack([A,np.array(cn).reshape(-1,28),np.diag(reg),np.diag(damp),np.eye(28)[6:]*.004])
        b=np.r_[b,vals,reg*pd,np.zeros(28),.004*(default-q[7:])]
        dq=lsq_linear(A,b,bounds=(np.r_[[-.02]*3,[-.2]*3,lo-q[7:]],np.r_[[.02]*3,[.2]*3,hi-q[7:]]),method="bvls",tol=1e-7).x
        q[:3]+=.82*dq[:3]
        mj.mju_quatIntegrate(q[3:7],dq[3:6],.82)
        q[7:]+=.82*dq[6:]
    return q

def report(plan):
    error=[]
    gaps=np.full((len(plan),5),.007)
    for i,q in enumerate(plan):
        for alt in [False,True]:
            for c,a,b in contacts(q,i,alt):
                col=4 if alt else min(a,b,3)
                gaps[i,col]=min(c.dist,gaps[i,col])
        error.append(np.linalg.norm(target[i]-data.xpos[body],axis=-1))
    error=np.array(error)*1000
    for i in [0,35,40,43,45,49,51,55,57,60,69,85,100,120,143,152,169,197]:
        print(i,round(error[i].mean(),1),round(error[i,tips].mean(),1),error[i,tips].round(1),(gaps[i]*1000).round(2))
    print("worst",error.mean(1).max(),error[:,tips].mean(1).max(),error[:,tips].mean(1).argmax())
    print("min gaps",gaps.min(0)*1000,gaps.argmin(0))
    print("max speed per frame",np.abs(np.diff(plan,axis=0)).max(0))
    
def build():
    h=target[0]
    z=(h[5]+h[17])/2-h[0]
    y=h[17]-h[5]
    x=np.cross(y,z)
    y=np.cross(z,x)
    basis=np.column_stack([x,y,z])
    r=Rotation.from_matrix(basis/np.linalg.norm(basis,axis=0))
    q=np.r_[h[0]+[0,-.016,.013],r.as_quat(scalar_first=True),default]
    out=[]
    for i in range(len(target)):
        q=solve(q.copy(),i,q,35 if not i else 9)
        out.append(q)
    return np.array(out)

if __name__=='__main__':
    plan=build()
    np.save(workspace/'leftdev/raw.npy',plan)
    report(plan)
    for j in range(2):
        prior=gaussian_filter1d(plan,1.6,axis=0)
        prior[:,3:7]/=np.linalg.norm(prior[:,3:7],axis=1,keepdims=True)
        plan=np.array([solve(q.copy(),i,q,6) for i,q in enumerate(prior)])
    plan=gaussian_filter1d(plan,1.1,axis=0)
    plan[:,3:7]/=np.linalg.norm(plan[:,3:7],axis=1,keepdims=True)
    report(plan)
    np.save(workspace/'leftdev/plan.npy',plan)
