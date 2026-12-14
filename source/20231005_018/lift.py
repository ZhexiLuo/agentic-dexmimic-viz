from sim import *
from scipy.interpolate import CubicSpline,PchipInterpolator
from scipy.optimize import minimize
from functools import lru_cache

def control(x):
    t=np.arange(0,len(x)-1+.01,.1)
    xi=CubicSpline(np.arange(len(x)),x)(t)
    w=Rot.from_rotvec(xi[:,3:6])
    v=np.gradient(xi[:,:3],axis=0)*300
    a=np.gradient(v,axis=0)*300
    wr=(w[:-1].inv()*w[1:]).as_rotvec()*300
    wr=np.vstack([wr[0],wr])
    ar=np.gradient(wr,axis=0)*300
    xt=xi[:,:3]+.21*v+.0108*a
    wt=w*Rot.from_rotvec(wr*.204+ar*.0012)
    f=xi[:,6:]+np.gradient(xi[:,6:],axis=0)*12
    return np.c_[p[0]+rr[0].apply(xt*.001),(rr[0]*wt).as_quat(scalar_first=True),np.clip(f,lo,hi)]

def pin(i,tip,near=None,wt=8):
    j=local[i].copy()
    j[tips]=tip
    return ik(j,near,wt,5 if near is not None else 2,n=45)

def path():
    q=pin(11,[[-54,25,4],[-31,-23,0],[-57,-23,0],[-82,-24,1],[-105,-24,1]])
    qa=pin(6,[[-54,37,6],[-31,-35,6],[-57,-35,6],[-82,-36,6],[-105,-36,6]],q)
    qb=pin(0,local[0,tips],qa,2)
    j=local[11].copy()
    j[tips]=[[-54,8,5],[-31,-8,-5],[-57,-7,-5],[-82,-7,-4],[-105,-8,-4]]
    def solve(j,near):
        def fn(x):
            res=pos(x)-j
            res[tips]*=10
            return np.r_[res.ravel(),(x[3:]-near[3:])*8,(x[:3]-near[:3])*4]
        return least_squares(fn,near,bounds=(np.r_[np.full(6,-np.inf),lo],np.r_[np.full(6,np.inf),hi]),max_nfev=40).x
    qc=solve(j,q)
    qd=qc.copy()
    qd[:3]+=[0,0,26]
    qe=qd.copy()
    qe[:3]+=[-5,5,100]
    x=PchipInterpolator([0,6,10,14,19,23,27],[qb,qa,q,qc,qc,qd,qe])(np.arange(28))
    return x

if __name__=='__main__':
    x=path()
    for i in [0,6,10,14]:
        print(i,x[i],pos(x[i],True)[tips])
        print([(c.geom.tolist(),round(c.dist*1e3,1)) for c in d.contact if c.geom.max()>=91 and c.dist<-.001][:10])
    np.save('path.npy',x)
    u=control(x)
    s,k,f=sim(world(x[0]),u)
    show(s,k,f)
    print(((k[8:22,tips]-p[0])@rr[0].as_matrix()*1000).round().astype(int).reshape(-1,15))
