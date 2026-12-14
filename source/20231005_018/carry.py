from ensemble import *
def relative(x):
    return np.r_[rr[0].inv().apply(x[:3]-p[0])*1e3,(rr[0].inv()*Rot.from_quat(x[3:7],scalar_first=True)).as_rotvec(),x[7:]]

def carried(x,i):
    return relative(world(x,i))

def grasp():
    j=local[44].copy()
    j[tips]=[[-54,4,10],[-32,2,-11],[-57,6,-10],[-83,11,-10],[-108,9,-10]]
    x=ik(j,weight=6,prior=3,n=60)
    print('grasp',x)
    print(pos(x)[tips])
    return x

def path_after(g):
    y=np.array([carried(g,i) for i in range(129)])
    y[:,3:6]=np.unwrap(y[:,3:6],axis=0)
    ref=(human-p[0])@rr[0].as_matrix()*1e3
    nodes=[83,88,93,98,102,105,108,111,114,117,120,123,126,128]
    v=y[80].copy()
    xs=[v]
    for i in nodes:
        j=ref[i].copy()
        j[tips,2]=np.maximum(j[tips,2],6.)
        v=ik(j,v,weight=3,prior=9,n=16)
        xs.append(v)
    y[80:]=PchipInterpolator([80]+nodes,xs)(np.arange(80,129))
    return smooth(y,1.1,axis=0)

def squeeze(g):
    q=g.copy()
    b=pos(q)
    for i in range(5):
        r=[(6,11),(11,15),(15,19),(19,23),(23,28)][i]
        def fun(z):
            v=g.copy()
            v[slice(*r)]=z
            tgt=b[tips[i]]+[0,0,-14 if i==0 else 10]
            return np.r_[(pos(v)[tips[i]]-tgt),5*(z-g[slice(*r)])]
        q[slice(*r)]=least_squares(fun,g[slice(*r)],bounds=(lo[r[0]-6:r[1]-6],hi[r[0]-6:r[1]-6])).x
    return q

def make_base():
    g=grasp()
    gc=squeeze(g)
    y=path_after(g)
    y[:,6:]+=np.interp(np.arange(129),[0,79,86],[1,1,0])[:,None]*(gc-g)[6:]
    np.save('after.npy',y)

def startlift(z):
    y=PchipInterpolator([0,5,10,14,18,22,27],np.vstack([np.zeros((2,15)),z.reshape(-1,15),z[-15:]]))(t)
    x=x0.copy()
    a=Rot.from_euler('xyz',y[:,3:6]*[.23,.07,.07])
    x[:,:3]=a.apply(x[:,:3]-tip)+tip+y[:,:3]*[5,9,9]
    x[:,3:6]=(a*a0).as_rotvec()
    x[:,6:11]+=y[:,6:11]*[.1,.08,.12,.1,.15]
    for i in [11,15,19,24]:
        x[:,i:i+4]+=y[:,11:]*[.08,.06,.15,.15]
    return x

def full(z,at=18,end=25):
    x=np.load('after.npy')
    y=startlift(z)
    a=np.clip((np.arange(28)-at)/(end-at),0,1)[:,None]
    a=a*a*(3-2*a)
    x[:28]=x[:28]*a+y*(1-a)
    return control(x)

def saveplan(u,file='leftdev/left.npz'):
    left=np.load(file)
    q=left['q']
    v=np.repeat(q,10,axis=0)
    v[:-10]+=np.tile(np.arange(10)/10.,128)[:,None]*np.repeat(q[1:]-q[:-1],10,axis=0)
    v[:,3:7]/=np.linalg.norm(v[:,3:7],axis=1,keepdims=True)
    np.savez('plan.npz',initial=np.r_[left['initial'],initial],q=np.c_[v[:1280],u[:1280]])

if __name__=='__main__':
    if not Path("after.npy").exists():make_base()
    z=np.load(sys.argv[1])
    u=full(z)
    print('trajectory',np.c_[startlift(z)[17:25,:6],np.load('after.npy')[17:25,:6]])
    chk(u[:311])
    show(*dr(u,1),3)
    saveplan(u)
