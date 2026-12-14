from roll import *
import avoid as left

def safe_left():
    original=np.load('left.npz')['q']
    q=original.copy()
    s=np.load('sim5.npy')
    d.qpos[14:43]=q[80]
    target=task.demo.hands['left'].joints_m[:,left.MANO]
    m.geom_margin[:52]=.016
    m.geom_margin[52:106]=.002
    m.geom_margin[106:]=.011
    for i in range(8,47):
        d.qpos[:14]=s[i*10,:14]
        d.qpos[-29:]=s[i*10,-29:]
        q[i*10]=left.fit(m,d,target[i],18)
    block=interp(q[80:461:10],np.arange(8,47),np.arange(80,461)/10,9)
    block[:,7:]=block[:,7:].clip(*m.actuator_ctrlrange[:22].T)
    block[:,3:7]*=np.sign((block[:,3:7]*original[80:461,3:7]).sum(1))[:,None]
    w=(smoothstep((np.arange(80,461)-80)/55)*smoothstep((460-np.arange(80,461))/60))[:,None]
    q[80:461]=original[80:461]*(1-w)+block*w
    q[:,3:7]=rot(q).as_quat(scalar_first=True)
    m.geom_margin[:]=0
    for i in range(10,42):
        d.qpos[:]=s[i*10]
        d.qpos[14:43]=q[i*10]
        mj.mj_fwdPosition(m,d)
        err=np.linalg.norm(d.xpos[left.BODIES]-target[i],axis=1)*1e3
        print(i,err.mean().round(1),err[T].mean().round(1),[(c.geom.tolist(),round(c.dist*1e3,1)) for c in d.contact if any(52<=g<106 for g in c.geom) and not all(52<=g<106 for g in c.geom)][:4])
    np.savez('clear7.npz',q=q)
def save2(id,ps,u):
    l=np.load('clear7.npz')['q']
    lc=feed(l)
    lc[:,7:]=np.clip(lc[:,7:],*m.actuator_ctrlrange[:22].T)
    np.savez('input'+id,ps=ps,u=u)
    np.savez_compressed('plan'+id,initial=np.r_[l[0],ps[0]],commands=np.c_[lc,u])
    shutil.copy('plan'+id+'.npz','plan.npz')
if __name__=='__main__':
    safe_left()
    ps,u=get('e5')
    z=np.zeros((161,6))
    t=np.arange(161)
    z[:,0]=3*smoothstep((t-30)/7)*smoothstep((51-t)/6)
    z[:,1]=4*smoothstep((t-30)/7)*smoothstep((51-t)/6)
    z[:,4]=4*smoothstep((t-32)/6)*smoothstep((49-t)/5)
    z[:,4]+=15*smoothstep((t-125)/9)*smoothstep((143-t)/5)
    z[:,0]-=3*smoothstep((t-126)/7)*smoothstep((143-t)/5)
    z[:,2]-=4*smoothstep((t-125)/8)*smoothstep((141-t)/5)
    ps,u=apply_mod(ps,u,z)
    save2('e7',ps,u)
