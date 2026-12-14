from place import *

def observed(batch):
    data=[]
    for i in range(5):
        pack=np.load(batch/'rollouts'/'wave-sim-dr'/f'seed-{100+i}'/'physical.npz')
        s=np.c_[pack['object_tool_pose'],pack['robot_q'][:,29:]]
        k=[]
        for q in s:
            d.qpos[43:]=q[7:]
            mj.mj_kinematics(m,d)
            k.append(d.xpos[body].copy())
        k=np.array(k)
        a=(s,k,np.zeros((len(k),12)))
        f=measure(a,0)
        score=np.load(batch/'reports'/'scores'/f'seed-{100+i}'/'frame_metrics.npz')
        print(i,'keypoint check',np.abs(f[:,2]-1000*score['hand_keypoint_error_m'][:,1]).max())
        data.append(a)
    return data

def stats(data):
    v=np.array([measure(a,0) for a in data])
    for a in v:
        print('peak',a[:,:4].max(0).round(1),'at',a[:,:4].argmax(0))
    print('excess',np.where((v[:,:,:4]>[30,30,40,50]).any(axis=(0,2)))[0])
    return v

if __name__=='__main__':
    label,src,dst=sys.argv[1:4]
    batch=Path(Path('agent/log/'+label).read_text().splitlines()[0])
    data=observed(batch)
    v=stats(data)
    for i in range(15,100):
        if np.any(v[:,i,:4]>[27,27,37,44]):print(i,v[:,i,0].round(1),v[:,i,1:4].max(0).round(1))
    u=np.load(src)
    z=updated(u,data,24,78,.62,1.3)
    np.save(dst,z)
    stats(data5(z))
