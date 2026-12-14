import os, glob, json
import mujoco as mj
import h2r_io
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.optimize import least_squares
from pathlib import Path

W=Path(os.environ['W'])
T=Path(os.environ['T'])
spec=next(W.glob('*probe/inputs/metric-specs/*'))
m=mj.MjModel.from_xml_path(str(T/'scene.xml'))
d=mj.MjData(m)
d.qpos[14:17]=[-.5,0,1.1]
ref=np.load(spec/'grid_reference.npz')
bind=json.loads((spec/'metric_spec.json').read_text())
ids=[38]+[m.body(i).id for i in bind['keypoints']['hands']['right']]
hand=ref['hand_right_keypoints_m']
tips=np.arange(4,21,4)
p,q=ref['poses'][:,0,:3],ref['poses'][:,0,3:]
rot=R.from_quat(q,scalar_first=True)
local=(hand-p[:,None])@rot.as_matrix()
xyz=local[:53].mean(0)
sur=np.load(spec/'surface_points.npz')['points'][0]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
limits=m.actuator_ctrlrange[22:]
def fk(x):
    r=rot[0]*R.from_rotvec(x[3:6])
    d.qpos[43:]=np.r_[p[0]+rot[0].apply(x[:3]),r.as_quat(scalar_first=True),x[6:]]
    mj.mj_kinematics(m,d)
    mj.mj_camlight(m,d)
    mj.mj_fwdPosition(m,d)
    return (d.xpos[ids]-p[0])@rot[0].as_matrix()

def initial():
    q0=[1.1,.05,.5,.05,.65]+[.78,.08,1.45,1.12]+[1.1,0,1.47,1.2]*2+[.11,1.1,.02,1.5,1.2]
    pts=fk(np.r_[np.zeros(6),q0])
    r=R.align_vectors(xyz-xyz[0],pts)[0]
    return np.r_[xyz[0],r.as_rotvec(),q0]

groups=[[107],[110],[113],[115,117],[119,121],[123],[125,127],[129,131],[133],[135,137],[139,141],[143],[145,147],[149,151,153],[155],[157,159]]
def distances():
    return np.array([min(mj.mj_geomDistance(m,d,i,j,.1,None) for i in grp for j in (8,9,10,11)) for grp in groups])
def check(x):
    a=fk(x)
    print('x',x)
    print('pts vs desired',np.c_[a,xyz]*1000)
    err=np.linalg.norm(a-local[:55],axis=2)*1000
    print('err',err.mean(1).max(),err[:,tips].mean(1).max(),err[:,tips].mean(1))
    print('dist',distances()*1000)
    print('contact',[(c.geom.tolist(),round(c.dist*1000,2)) for c in d.contact if max(c.geom)>106])
def solve(x0,pre=1.5,group=(0,1,3,4,5,7,8,10,11,13,14),shift=0):
    w=np.ones((21,1))
    w[tips]=2.8
    target=xyz.copy()
    target[:,0]+=shift*.001
    def loss(x):
        a=fk(x)
        ds=distances()*1000
        selfc=np.zeros((54,54))
        for c in d.contact:
            i,j=sorted(c.geom)
            if i>=106:selfc[i-106,j-106]=min(c.dist*1000,selfc[i-106,j-106])
        return np.r_[((a-target)*1000*w).ravel(),(x[6:]-x0[6:])*9,np.minimum(ds+pre,0)*30,(ds[list(group)]+pre)*6,np.linalg.norm(selfc,axis=1)*18]
    res=least_squares(loss,x0,bounds=(np.r_[np.full(6,-np.inf),limits[:,0]],np.r_[np.full(6,np.inf),limits[:,1]]),diff_step=1e-5,max_nfev=65,ftol=1e-5,verbose=1)
    return res.x
if __name__=='__main__':
    print(ids,ref.files,sur.shape,sur.min(0),sur.max(0))
    x=initial()
    check(x)
    x=solve(x)
    check(x)
    np.save(W/'grip.npy',x)
