from progress import *
from scipy.optimize import least_squares
from scipy.spatial.transform import RotationSpline
def shapes(u,frame):
    w=[]
    loc=[]
    for i in range(5):
        s,k,f=dr(u[:10*frame+1],i)
        o=Rot.from_quat(s[-1,3:7],scalar_first=True)
        w.append((o.inv()*Rot.from_quat(s[-1,10:14],scalar_first=True)).as_rotvec())
        loc.append((k[-1]-s[-1,:3])@o.as_matrix()*1e3)
    r=Rot.from_rotvec(w).mean()
    loc=np.array(loc)
    print('shape',np.c_[loc.mean(0),local[45]].round().astype(int))
    print('rotation',np.array(w).round(2))
    return r,loc.mean(0)

def fit(b,display=False):
    sel=np.r_[0:21]
    pts=np.array([[-.12,0,0],[-.06,0,0],[0,0,0],[.07,.026,0],[.07,-.026,0],[.13,.03,0],[.13,-.03,0]])*1e3
    X=[]
    last=np.zeros(6)
    for i in range(19,91):
        def res(z):
            x=z[:3]
            r=Rot.from_rotvec(z[3:])
            dif=r.apply(b)+x-local[i]
            e=np.linalg.norm(dif,axis=-1)
            d=np.linalg.norm(r.apply(pts)+x-pts,axis=-1).mean()
            a=r.magnitude()*57.296
            return np.r_[dif.ravel()*.07,dif[tips].ravel()*.18,e[tips].mean(),e.mean()*.65,d*.4,a*.4,
                         max(0,d-33)*3,max(0,a-20)*3,max(0,e[tips].mean()-21)*3,max(0,e.mean()-32)*3,
                         (z-last)*[.4,.4,.4,15,15,15]]
        ans=least_squares(res,last,max_nfev=15)
        last=ans.x
        X.append(last)
        if display and (i%4==0 or i in [25,26,27]):
            print(i,'tip hand surface angle',np.round(ans.fun[-14:-10]/[1,.65,.4,.4],1),'shift',last[:3].round(1),'angle',np.round(last[3:]*57.3,1))
    return np.array(X)

def pose(b,r,shift):
    ids=np.clip(np.arange(129)-19,0,len(shift)-1)
    rrw=rr*Rot.from_rotvec(shift[ids,3:])
    wrist=p+rr.apply(shift[ids,:3]*.001)+rrw.apply(b[0]*.001)
    wrist_r=rrw*r
    return wrist,wrist_r

def feedforward(w,r,sigma=1.2):
    ws=smooth(w,sigma,axis=0)
    qr=r.as_quat(scalar_first=True)
    qr[1:]*=np.cumprod(np.sign((qr[1:]*qr[:-1]).sum(1)))[:,None]
    rs=Rot.from_quat(smooth(qr,sigma,axis=0),scalar_first=True)
    ti=np.arange(1290)/10
    cs=CubicSpline(np.arange(129),ws)
    sp=RotationSpline(np.arange(129),rs)
    x=cs(ti)+cs(ti,1)*6.35+cs(ti,2)*9.7
    w=sp(ti)*Rot.from_rotvec(sp(ti,1)*6.2+sp(ti,2)*1.3)
    return np.c_[x,w.as_quat(scalar_first=True)][:1280]

def merge(u,w,start,end,rev=76):
    v=u.copy()
    fac=np.interp(np.arange(len(u))*.1,[start,end,rev,rev+7],[0,1,1,0])[:,None]
    v[:,:3]+=fac*(w[:,:3]-v[:,:3])
    r=Rot.from_quat(v[:,3:7],scalar_first=True)
    delta=(r.inv()*Rot.from_quat(w[:,3:7],scalar_first=True)).as_rotvec()
    v[:,3:7]=(r*Rot.from_rotvec(delta*fac)).as_quat(scalar_first=True)
    return v

if __name__=='__main__':
    u=np.load(sys.argv[1])
    r,b=shapes(u,int(sys.argv[2]))
    shift=fit(b,True)
    w,rot=pose(b,r,shift)
    target=feedforward(w,rot)
    np.savez('aim.npz',w=w,rot=rot.as_quat(),b=b,r=r.as_quat(),shift=shift)
    for j,(st,en) in enumerate([(24,26),(25,27),(26,28)]):
        a=merge(u,target,st,en)
        np.save(f'fly{j}',a)
        out=dr(a[:741],1)
        print('fly',j,measure(out,0)[24::5].round().astype(int).T)
