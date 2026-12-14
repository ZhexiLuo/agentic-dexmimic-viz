import os
import numpy as np
import mujoco as mj
import h2r_io
from scipy.spatial.transform import Rotation as Rot
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d as smooth

task=h2r_io.load_task(os.environ['T'])
model=m=mj.MjModel.from_xml_path(str(task.scene_xml))
d=mj.MjData(m)
d.qpos[14:17]=[-.4,0,1.4]
np.set_printoptions(precision=3,suppress=True,linewidth=170)
p,quat=task.demo.part_pose('tool')
rr=Rot.from_quat(quat,scalar_first=True)
man=[0,13,14,15,16,1,2,3,17,4,5,6,18,10,11,12,19,7,8,9,20]
human=task.demo.hands['right'].joints_m[:,man]
body=np.array([38,40,42,43,45,47,48,49,51,53,54,55,57,59,60,61,63,66,67,68,70])
local=(human-p[:,None])@rr.as_matrix()*1000
tips=np.arange(4,21,4)
lo,hi=m.jnt_range[-22:].T

def world(x,i=0):
    return np.r_[p[i]+rr[i].apply(x[:3]*.001),(rr[i]*Rot.from_rotvec(x[3:6])).as_quat(scalar_first=True),x[6:]]

def pos(x,collide=False):
    d.qpos[43:]=world(x)
    mj.mj_kinematics(m,d)
    if collide:
        mj.mj_fwdPosition(m,d)
    return (d.xpos[body]-p[0])@rr[0].as_matrix()*1000

def guess(j):
    q=np.r_[1,.1,.3,0,.4,[.4,0,.7,.4]*3,.1,.5,0,.8,.4]
    b=pos(np.r_[np.zeros(6),q])
    sel=[0,1,5,9,13,17]
    r=Rot.align_vectors(j[sel]-j[sel].mean(0),b[sel]-b[sel].mean(0))[0]
    return np.r_[j[sel].mean(0)-r.apply(b[sel].mean(0)),r.as_rotvec(),q]

def ik(j,start=None,weight=3,prior=.8,n=30):
    if start is None:start=guess(j)
    w=np.ones((21,1))
    w[tips]=weight
    def fun(x):
        return np.r_[((pos(x)-j)*w).ravel(),(x[3:]-start[3:])*prior]
    return least_squares(fun,start,bounds=(np.r_[np.full(6,-np.inf),lo],np.r_[np.full(6,np.inf),hi]),max_nfev=n).x

def verts(i):
    a=m.geom_dataid[i]
    v=m.mesh_vert[m.mesh_vertadr[a]:m.mesh_vertadr[a]+m.mesh_vertnum[a]]
    return ((v@d.geom_xmat[i].reshape(3,3).T+d.geom_xpos[i])-p[0])@rr[0].as_matrix()*1e3

def report(x,j):
    b=pos(x,True)
    print('x',x)
    print(np.c_[b,j,np.linalg.norm(b-j,axis=1)].round().astype(int))
    for c in d.contact:
        if max(c.geom)>90: print('contact',c.geom,round(c.dist*1000,2),((c.pos-p[0])@rr[0].as_matrix()*1000).round(1))
    for i in [99,101,109,111,119,121,129,131,141,143]:
        v=verts(i)
        print(i,v.min(0).round(1),v.max(0).round(1),v[v[:,2].argmin()].round(1))

if __name__=='__main__':
    print('friction',m.geom_friction[111],m.geom_solref[111],m.geom_solimp[111],m.geom_solref[7],m.geom_solimp[7],m.dof_armature[40:])
    for i in [11,39]:
        j=local[i].copy()
        report(ik(j),j)
    for i in range(0,109,2):
        print(i,(p[i]*1000).round().astype(int),(rr[0].inv()*rr[i]).as_rotvec(degrees=True).round().astype(int),local[i,tips].round().astype(int).ravel(), (human[i,tips,2]*1000-750).round().astype(int))
