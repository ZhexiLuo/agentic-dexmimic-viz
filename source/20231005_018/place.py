from correct import *
def data5(u,n=1280):
    with Pool(5) as pool:
        return pool.map(simulate_pair,[(u[:n],i) for i in range(5)])

def closeup(u):
    o=data5(u,811)
    raw=[]
    a=[]
    for s,k,f in o:
        obj=R.from_quat(s[:,3:7],scalar_first=True)
        wr=R.from_quat(s[:,10:14],scalar_first=True)
        raw.append((obj.inv()*wr).as_rotvec())
        a.append(((k-s[:,None,:3])@obj.as_matrix())*1e3)
    return R.from_rotvec(np.array(raw)[:,74:80].reshape(-1,3)).mean(),np.mean(np.array(a)[:,74:80],axis=(0,1))

def lower(u,r,b,z,tilt,rx,dy,dx,off,dur,amp):
    ref=np.load('aim.npz')
    sh=ref['shift']
    sh[80-19:,:]=[dx,dy,z,rx/57.3,tilt/57.3,0]
    w,rot=pose(b,r,sh)
    w[89:]=w[89]
    rot[89:]=rot[89]
    cmd=feedforward(w,rot,1.3)
    v=merge(u,cmd,76,80,off+1)
    v[:760]=u[:760]
    t=np.arange(1280)/10
    g=u[740,7:]
    y=np.interp(t,[78,off-1,off,off+dur,off+dur+4],[1,1,amp,0,0])
    v[:,7:]+=((g-u[:,7:])*y[:,None])*(t>=78)[:,None]
    v[:,7:]=v[:,7:].clip(lo,hi)
    return v

def display(u):
    data=data5(u)
    e=np.array([measure(o,0) for o in data])
    for j in [19,20,27,30,33,38,50,70,75,*range(78,98),100,105,110,115,119,122,125,127]:
        print(j,'r',e[:,j,0].round().astype(int),'tip hand surf',e[:,j,1:4].max(0).round().astype(int),'g',e[:,j,4].round().astype(int))
    return data

if __name__=='__main__':
    u=np.load('adj6.npy')
    r,b=closeup(u)
    np.savez('grip.npz',r=r.as_quat(),b=b)
    print(r.as_rotvec(),b[[0,*tips]])
    v=lower(u,r,b,-3,-2,0,6,10,88,3,1)
    np.save('low',v)
    display(v)
