from flight import *
from scipy.spatial.transform import Rotation as R
pts=np.array([[-.12,0,0],[-.06,0,0],[0,0,0],[.07,.026,0],[.07,-.026,0],[.13,.03,0],[.13,-.03,0]])
def delta(data,j):
    s=np.stack([o[0][j] for o in data])
    k=np.stack([o[1][j] for o in data])
    wo=s[:,None,7:10]
    o=R.from_quat(s[:,3:7],scalar_first=True)
    obj=pts@o.as_matrix().transpose(0,2,1)+s[:,None,:3]
    ref=rr[j].apply(pts)+p[j]
    def residual(x):
        dr=R.from_rotvec(x[3:]*.01)
        m=dr.as_matrix().T
        base=wo+x[:3]*.001
        diff=(base+(k-wo)@m-human[j])*1000
        de=np.linalg.norm(diff,axis=2)
        err=(base+(obj-wo)@m-ref)*1000
        ang=(rr[j].inv()*dr*o).as_rotvec(degrees=True)
        metrics=np.c_[np.linalg.norm(ang,axis=1),de[:,tips].mean(1),de.mean(1),np.linalg.norm(err,axis=2).mean(1)]
        return np.concatenate([(np.maximum(metrics-[20,21,32,33],0)*[1.,1.3,1.2,.9]).ravel(),ang.ravel()*.22,err.ravel()*.054,diff.ravel()*.035,diff[:,tips].ravel()*.072,x*.24])
    opt=least_squares(residual,np.zeros(6),max_nfev=8)
    return opt.x

def updated(u,data,start,end,rate=.75,sigma=1.35,rev=3):
    dx=np.array([delta(data,i) for i in range(start,end+1)])
    dx=smooth(dx,sigma,axis=0)
    w=np.stack([o[0][start:end+1,7:10] for o in data]).mean(0)
    r=R.from_quat(data[0][0][start:end+1,10:14],scalar_first=True)
    x=dx[:,:3]*rate*.001
    dr=R.from_rotvec(dx[:,3:]*rate*.01)
    ti=np.arange((end-start)*10)*.1
    spline=CubicSpline(np.arange(len(dx)),x)
    sp=RotationSpline(np.arange(len(dx)),r)
    sp2=RotationSpline(np.arange(len(dx)),dr*r)
    du=spline(ti)+spline(ti,1)*6.3+spline(ti,2)*9.5
    a=sp(ti)*R.from_rotvec(sp(ti,1)*6.1+sp(ti,2)*1.2)
    b=sp2(ti)*R.from_rotvec(sp2(ti,1)*6.1+sp2(ti,2)*1.2)
    out=u.copy()
    cur=out[start*10:end*10]
    fac=np.interp(ti,[0,1.2,end-start-rev,end-start],[0,1,1,0])[:,None]
    cur[:,:3]+=du*fac
    cur[:,3:7]=(R.from_rotvec((b*a.inv()).as_rotvec()*fac)*R.from_quat(cur[:,3:7],scalar_first=True)).as_quat(scalar_first=True)
    return out

def simulate_pair(arg):
    u,i=arg
    return dr(u,i)

def iterations(u,name,st,en,num,rate,sigma):
    with Pool(5) as pool:
        for j in range(num+1):
            data=pool.map(simulate_pair,[(u[:en*10+1],i) for i in range(5)])
            a=np.array([measure(o,0) for o in data])
            print('iter',j,'peak per-frame',a[:,:en-3].max(0)[st::4].round().astype(int).T)
            print('maxima',a[:,st:en-3,:4].max(1).round(1),'which',a[:,st:en-3,:4].argmax(1)+st)
            np.save(name+str(j),u)
            if j<num:u=updated(u,data,st,en,rate,sigma)
if __name__=='__main__':
    args=sys.argv
    iterations(np.load(args[1]),args[2],int(args[3]),int(args[4]),int(args[5]),float(args[6]),float(args[7]))
