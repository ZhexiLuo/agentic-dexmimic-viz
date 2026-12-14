from retract import *
from scipy.spatial.transform import Slerp
from pathlib import Path
import json,copy
w=Path(os.environ['W'])
run=Path((w/'log/first').read_text().strip())/'rollouts/brush-sim-dr'
phys=dict(np.load(run/'effective_physics.npz'))
material=mj.MjModel.from_xml_path(str(run/'materialized.xml'))
def make_env(k):
    model=copy.copy(material)
    for name,arr in phys.items():
        v=arr[k]
        if name=='kp':
            model.actuator_gainprm[:,0]=v
            model.actuator_biasprm[:,1]=-v
        elif name=='kd':model.actuator_biasprm[:,2]=-v
        elif name!='pose_servo_gains':getattr(model,name)[:]=v
    data=mj.MjData(model)
    mj.mj_setConst(model,data)
    path=run/f'seed-{k+100}'
    rd=json.loads((path/'randomization.json').read_text())
    bias=np.array([rd['observation_bias']['finger_joint_rad'][model.joint(j).name] for j in range(3,25)])
    delays=np.zeros(1311,int)
    for j,row in enumerate(rd['action_delays']):
        if row['delivery_tick']<1311:delays[row['delivery_tick']]=j
    delays=np.maximum.accumulate(delays)
    loads=np.repeat(np.load(path/'disturbance.npz')['wrench'],10,axis=0)
    model.geom_contype[(model.geom_bodyid>=model.body('right_wrist_carriage').id) | (model.geom_bodyid==1)]=0
    model.geom_conaffinity[(model.geom_bodyid>=model.body('right_wrist_carriage').id) | (model.geom_bodyid==1)]=0
    model.body_contype[model.body('right_wrist_carriage').id:]=0
    model.body_conaffinity[model.body('right_wrist_carriage').id:]=0
    model.body_contype[1]=0
    model.body_conaffinity[1]=0
    return model,phys['pose_servo_gains'][k,0],bias,delays,loads
envs=[make_env(i) for i in range(5)]
class Trial:
    def __init__(self,k,x,a,cut=870):
        self.m,self.g,self.bias,self.delay,self.dist=envs[k]
        self.state=mj.MjData(self.m)
        self.state.qpos[14:43]=x
        self.state.qpos[17:21]/=norm(self.state.qpos[17:21])
        self.state.qpos[43:46]=[1,1,1]
        self.state.qpos[:3]=[-.5,0,.3]
        self.cut=cut
        self.out=np.empty((132,106))
        self._run(self.state,a,0,cut)
    def _run(self,d,a,first,end):
        model=self.m
        g,h,g2,h2=self.g
        q=d.qpos[14:43]
        v=d.qvel[12:40]
        f=d.qfrc_applied[12:18]
        ctrl=np.clip(a[:,7:]-self.bias,low,high).astype(np.float32)
        for i in range(first,end):
            if i%10==0:
                mj.mj_kinematics(model,d)
                self.out[i//10,:43]=d.qpos[:43]
                self.out[i//10,43:]=d.xpos[ids].ravel()
            if i==1310:break
            j=self.delay[i]
            u=a[j]
            d.ctrl[:22]=ctrl[j]
            d.xfrc_applied[1:3]=self.dist[i]
            mj.mju_subQuat(f[3:],u[3:7],q[3:7])
            f[:3]=g*(u[:3]-q[:3])-h*v[:3]
            f[3:]=g2*f[3:]-h2*v[3:6]
            mj.mj_step(model,d)
    def __call__(self,a,last=131):
        state=copy.copy(self.state)
        self._run(state,a,self.cut,last*10+1)
        return self.out[:last+1].copy()
def path2(v=None,track=None):
    if v is None:v=np.zeros(18)
    if track is None:track=rev(mode=1,dx=2,dz=-4)
    tr=track.copy()
    vals=np.array(v)
    seq=curve([(80,[0,0,0,0]),(94,vals[0:4]),(101,vals[4:8]),(106,vals[8:12]),(110,vals[12:16]),(114,[0,0,0,0])])
    offset=rr.apply(seq[:,:3]*.001)
    theta=R.from_rotvec(np.c_[np.zeros((132,2)),seq[:,3]],degrees=True)
    loc=tr[:,:3]-pp
    tr[:,:3]+=offset+theta.apply(loc)-loc
    tr[:,3:7]=quat(theta*rot(tr[:,3:7]))
    u=curve([(96,0),(103,1),(108,1),(112,0)])
    tr[:,7]+=u*vals[16]
    tr[:,10]+=u*vals[17]
    return tr
def build(track):
    return actions(track,start=.008)
def base():
    x,a,_=build(rev(mode=1,dx=2,dz=-4))
    plans=[Trial(k,x,a,cut=760) for k in range(5)]
    for k,plan in enumerate(plans):
        out=plan(a)
        orig=np.load(f'oc{k+100}.npy')
        perf(out)
        print('drift',np.round(np.max(norm(out[:,:14]-orig[:,:14]).reshape(12,11),axis=1),3))
    return plans
if __name__=='__main__':
    trials=base()
    for i,v in enumerate([
       [6,-11,-4,-6,6,-13,-5,-6,4,-9,-4,-4,0,0,0,0,0,0],
       [4,-8,-7,-6,8,-14,-7,-5,8,-7,-6,-5,0,0,0,0,-.05,.1],
       [5,-13,-5,-4,6,-17,-7,-5,2,-8,-7,-4,0,0,0,0,-.1,.1],
       [4,-10,-8,2,7,-16,-9,2,4,-7,-5,1,0,0,0,0,0,0],
       [4,-12,-10,5,9,-17,-11,5,6,-5,-6,3,0,0,0,0,0,0]
    ]):
        _,a,sm=build(path2(v))
        for k,plan in enumerate(trials):
            out=plan(a)
            print(i,k,end=' ')
            perf(out)
            np.save(f'trial{i}{k}.npy',out)
