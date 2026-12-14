from kin import *
from xml.etree import ElementTree as ET
from pathlib import Path
import ctypes as ct
import time

def reduced():
    xml=ET.parse(task.scene_xml)
    root=xml.getroot()
    root.remove(root.find("keyframe"))
    for tag in ('worldbody','contact','actuator','asset'):
        parent=root.find(tag)
        for e in list(parent):
            if e.get('name',e.get('body1','')).startswith(('target','object_target','left')):
                parent.remove(e)
            elif 'file' in e.attrib:
                e.set('file',str((task.scene_xml.parent/e.get('file')).resolve()))
    return mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))

sm=reduced()
sd=mj.MjData(sm)
lib=ct.CDLL(str(Path('dynamics2.so').resolve()))
lib.roll.restype=None
lib.roll.argtypes=[ct.c_void_p]*4+[ct.c_int]+[ct.c_void_p]*4
gains=np.array([300.,62.413364,20.,4.06153])
init=np.r_[p[0],quat[0]]
def sim(q,u,g=gains,model=sm,data=sd):
    start=np.ascontiguousarray(np.r_[init,q,np.zeros(68)])
    u=np.ascontiguousarray(u)
    n=(len(u)+9)//10
    state=np.empty((n,36))
    kp=np.empty((n,21,3))
    f=np.zeros((n,12))
    lib.roll(model._address,data._address,start.ctypes.data,u.ctypes.data,len(u),state.ctypes.data,kp.ctypes.data,f.ctypes.data,g.ctypes.data)
    return state,kp,f

def show(s,k,f,step=1):
    n=len(k)
    r=Rot.from_quat(s[:,3:7],scalar_first=True)
    a=(rr[0].inv()*r).as_rotvec(degrees=True)
    b=(rr[:n].inv()*r).magnitude()*57.296
    t=(s[:,:3]-p[:n])@rr[0].as_matrix()*1000
    err=np.linalg.norm(k-human[:n],axis=2)*1000
    print('fr  xyz err, angle xyz, angle err, hand tip err, table tool')
    for i in range(0,n,step):
        print(i,np.r_[t[i],a[i],b[i],err[i].mean(),err[i,tips].mean()].round().astype(int),f[i,:5].round(1),f[i,6:11].round(1))

if __name__=='__main__':
    print(sm.nq,sm.nbody,sm.body(3).name,sm.body(10).name,sm.joint(1).name,sm.opt)
    x=ik(local[11])
    x[2]+=8
    q=world(x)
    u=np.tile(q,(301,1))
    tic=time.time()
    for i in range(5):s,k,f=sim(q,u)
    print('timing',(time.time()-tic)/5)
    show(s,k,f,3)
