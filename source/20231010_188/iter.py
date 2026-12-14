from clear import *
from stats import stats

def err_table(id):
    S=load_run(id)
    Y=markers(S)
    ps,u=get(id)
    w=ps[::10]
    delta=(S[:,:,-29:-26]-w[None,:,:3])*1000
    angles=np.array([(rot(s[:,-29:])*rot(w).inv()).as_rotvec()*57.3 for s in S])
    values=[]
    a=np.load('corr'+id+'.npz')
    for i in range(161):
        z=a['z'][i]
        ids0=np.where((a['prior'][i]>[40,30,50,30]))[0]
        if i not in [21,25,27,30,34,36,38,40,43,60,90,110,119,122,124] and not 126<=i<=143:continue
        print(i,a['prior'][i].round(1),a['after'][i].round(1),z.round().astype(int),delta[:,i].mean(0).round().astype(int))
def adj_left(id):
    l=np.load('clear7.npz')['q'].copy()
    S=load_run(id)
    a=np.empty((5,161,21,3))
    for i,j in np.ndindex(5,161):
        d.qpos[:]=S[i,j]
        mj.mj_kinematics(m,d)
        a[i,j]=d.xpos[left.BODIES]
    target=task.demo.hands['left'].joints_m[:,left.MANO]
    err=a-target
    out=err[:,:,T].mean(2).mean(0)
    for i in range(18,36):
        print(i,(np.linalg.norm(err[:,i,T],axis=2).mean(1)*1000).round(1),'mean',(out[i]*1000).round(1))
def refine2(src,dest,gain=.9,sig=1.25,late=1.0):
    ps,u=get(src)
    a=np.load('corr'+src+'.npz')
    z=a['z'].copy()
    t=np.arange(161)
    mask=smoothstep((t-20)/5)*smoothstep((145-t)/4)
    mask*=np.minimum(1,np.maximum(.2,np.max(a['prior']/[40,30,50,30],axis=1)-.92)*15)
    z[129:]*=late
    z=smooth(z*mask[:,None],sig,axis=0)*gain
    z[:20]=0
    ps,u=apply_mod(ps,u,z)
    save2(dest,ps,u)
if __name__=='__main__':
    if len(sys.argv)>2:
        refine2(sys.argv[1],sys.argv[2],*map(float,sys.argv[3:]))
    else:
        err_table(sys.argv[1])
        adj_left(sys.argv[1])
