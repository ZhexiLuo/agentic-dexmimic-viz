from loop import *
from copy import copy
from scipy.spatial.transform import RotationSpline

def envs(id):
    p=Path(Path('agent/log/'+id).read_text().splitlines()[0])/'rollouts/tracking-sim-dr'
    a=dict(np.load(p/'effective_physics.npz'))
    for n in range(5):
        j=json.loads((p/f'seed-{100+n}/randomization.json').read_text())
        mi=copy(m)
        for k in ('body_mass','body_ipos','body_inertia','dof_damping','dof_armature','dof_frictionloss'):
            getattr(mi,k)[:]=a[k][n]
        mi.actuator_gainprm[:,0]=a['kp'][n]
        mi.actuator_biasprm[:,1]=-a['kp'][n]
        mi.actuator_biasprm[:,2]=-a['kd'][n]
        mi.geom_friction[mi.geom_contype!=0]=a['geom_friction'][n]
        di=mj.MjData(mi)
        mj.mj_setConst(mi,di)
        bias=np.array(list(j['observation_bias']['finger_joint_rad'].values())[-22:])
        arr=np.full(1601,-1)
        for k,rec in enumerate(j['action_delays']):
            t=rec['delivery_tick']
            if t<=1600:arr[t]=k
        yield mi,di,a['pose_servo_gains'][n,-1],bias,np.maximum.accumulate(arr)

def shortsim(env,init,u,first=125,stop=150):
    mi,di,gain,bias,arr=env
    mj.mj_resetData(mi,di)
    di.qpos[:]=init[0]
    di.qvel[:]=init[1]
    di.qpos[14:17]=[0,-1,1]
    di.qvel[12:40]=0
    rel=np.zeros(3)
    out=np.empty((stop-first+1,m.nq))
    for i in range(first*10,stop*10+1):
        if i%10==0:out[i//10-first]=di.qpos
        target=u[arr[i]]
        mj.mju_subQuat(rel,target[3:7],di.qpos[-26:-22])
        di.qfrc_applied[-28:-25]=gain[0]*(target[:3]-di.qpos[-29:-26])-gain[1]*di.qvel[-28:-25]
        di.qfrc_applied[-25:-22]=gain[2]*rel-gain[3]*di.qvel[-25:-22]
        di.ctrl[-22:]=target[7:]-bias
        mj.mj_step(mi,di)
    return out

def start(s,i):
    v=np.empty(m.nv)
    mj.mj_differentiatePos(m,v,2/30,s[i-1],s[i+1])
    return s[i],v

def compare(id):
    S=load_run(id)
    ps,u=get(id)
    for s,env in zip(S,envs(id)):
        simq=shortsim(env,start(s,125),u)
        di=analyze(simq,s[125:151])
        print('error',np.linalg.norm(di[:,:3],axis=1)[::3].round(1),np.linalg.norm(di[:,3:],axis=1)[::3].round(1))

if __name__=='__main__':compare(sys.argv[1])
