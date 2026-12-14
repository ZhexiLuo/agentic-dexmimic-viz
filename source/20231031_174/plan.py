import os
import numpy as np
import mujoco as mj
import h2r_io
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot
from scipy.ndimage import gaussian_filter1d
from pathlib import Path

base=Path(__file__).parent
task=h2r_io.load_task(os.environ['T'])
demo=task.demo
model=mj.MjModel.from_xml_path(str(task.scene_xml))
data=mj.MjData(model)
order=[0,13,14,15,16,1,2,3,17,4,5,6,18,10,11,12,19,7,8,9,20]
tips=np.arange(4,21,4)
def quat(a):return a.as_quat(scalar_first=True)
def rot(a):return Rot.from_quat(a,scalar_first=True)
def obj(k):
    p,q=demo.part_pose(k)
    return p,rot(q)
p,a=obj('tool')
c,b=obj('target')
refs=[demo.hands[s].joints_m[:,order].astype(float) for s in task.hand_sides]
local=(refs[1]-p[:,None])@a.as_matrix()
np.set_printoptions(precision=3,suppress=True)
def ids(side):
    names=['hand_C_MC']
    for f in ['thumb','index','middle','ring','pinky']:
        names.extend([f+'_'+j for j in (['MC','PP','DP','fingertip'] if f=='thumb' else ['PP','MP','DP','fingertip'])])
    return np.array([model.body(side+'_'+n).id for n in names])
bodies=[ids(s) for s in task.hand_sides]
def qpose(x):
    return np.r_[x[:3],quat(Rot.from_rotvec(x[3:6])),x[6:]]
def fk(x,hand=1):
    start=14+hand*29
    data.qpos[start:start+29]=qpose(x)
    mj.mj_kinematics(model,data)
    mj.mj_comPos(model,data)
    return data.xpos[bodies[hand]]
def fit(x,hand,target,weights,reg,iterations=30):
    start=20+23*hand
    lower,upper=model.jnt_range[3+23*hand:25+23*hand].T
    def cost(z):
        return np.r_[((fk(z,hand)-target)*weights[:,None]).ravel(),reg*(z-x)]
    def jac(z):
        fk(z,hand)
        J=np.empty((21,3,model.nv))
        for j,i in enumerate(bodies[hand]):mj.mj_jacBody(model,data,J[j],None,i)
        v=J[:,:,12+28*hand:40+28*hand].copy()
        r=z[3:6]
        ang=np.linalg.norm(r)+1e-15
        u,vv,w=r
        K=np.array([[0,-w,vv],[w,0,-u],[-vv,u,0]])
        v[:,:,3:6]=v[:,:,3:6]@(np.eye(3)-(1-np.cos(ang))/ang**2*K+(ang-np.sin(ang))/ang**3*K@K)
        return np.vstack([(v*weights[:,None,None]).reshape(-1,28),np.diag(reg)])
    return least_squares(cost,x,jac,bounds=(np.r_[[-np.inf]*6,lower],np.r_[[np.inf]*6,upper]),max_nfev=iterations).x
def init(hand,ref):
    z=ref[9]-ref[0]
    z/=np.linalg.norm(z)
    y=(ref[5]-ref[17])*(2*hand-1)
    x=np.cross(y,z)
    x/=np.linalg.norm(x)
    r=Rot.from_matrix(np.stack([x,np.cross(z,x),z],1))
    return np.r_[ref[0],r.as_rotvec(),.8,0,.2,0,.4,[.35,0,.4,.2]*3,.1,.35,0,.4,.2]
def grasp():
    ref=local[45:78].mean(0)
    target=ref.copy()
    target[tips]=np.array([[-98,53,-4],[-69,6,-4],[-94,6,-4],[-119,6,-4],[-143,6,-4]])*.001
    target[[3,7,11,15,19]]=target[tips]+np.array([[0,7,25],[0,-14,21],[0,-14,21],[0,-14,21],[0,-14,21]])*.001
    target[[2,6,10,14,18],2]=.05
    target[[5,9,13,17],2]=.07
    weights=np.ones(21)
    weights[tips]=15
    weights[tips-1]=3
    x=init(1,target)
    reg=np.r_[[.1]*3,[.015]*3,[.008]*22]
    return fit(x,1,target,weights,reg,100)
def inspect(x):
    pts=fk(x)
    print('pose',x,'points',np.round(pts*1000).astype(int))
    print('errors',np.linalg.norm(pts-local[50],axis=-1)*1000)
    data.qpos[:7]=[0,0,0,1,0,0,0]
    data.qpos[7:10]=[0,1,0]
    data.qpos[14:17]=[0,0,1.5]
    mj.mj_forward(model,data)
    for i in range(105,158):
        if not model.geom_contype[i] and not model.geom_conaffinity[i]:continue
        seg=np.zeros(6)
        dist,j=min((mj.mj_geomDistance(model,data,i,j,.02,None),j) for j in range(3,25))
        if dist<.02:
            mj.mj_geomDistance(model,data,i,j,.02,seg)
            print(i,j,round(dist*1000,2),np.round(seg*1000,1))
    print('self',[(ct.geom.tolist(),round(ct.dist*1000,2)) for ct in data.contact if min(ct.geom)>100])
if __name__=='__main__':
    inspect(grasp())
    print(model.actuator_ctrlrange[22:])
    print(model.dof_damping[-28:],model.dof_frictionloss[-28:])
    print('inertia',model.body_ipos[1],model.body_inertia[1])
    print('init',model.qpos0[:14])
    print('joint names',task.robot.semantics['joint_names'])

