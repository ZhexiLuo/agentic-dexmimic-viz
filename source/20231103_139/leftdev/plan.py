from fit import *
from scipy.ndimage import gaussian_filter1d as gf
from scipy.interpolate import CubicSpline

def targets():
    pp=gf(p,1.6,axis=0)
    yaw=(r*r[0].inv()).as_rotvec()[:,2]
    rr=R.from_rotvec(np.c_[np.zeros((132,2)),gf(yaw,1.6)])*r[0]
    return pp,rr
pp,rr=targets()
def keypoints(local, i):
    return pp[i]+rr[i].apply(local)
def scene(i):
    d.qpos[7:14]=np.r_[pp[i],quat(rr[i])]
def generate():
    track=np.empty((132,29))
    scene(31)
    track[31]=solve(align(zeros,J[31]),J[31],25,verbose=True)
    for seq,direction in [(range(30,-1,-1),-1),(range(32,132),1)]:
        for i in seq:
            scene(i)
            prev=i-direction
            q0=world(local(track[prev],pp[prev],rr[prev]),pp[i],rr[i])
            quick=np.linalg.norm(J[i].mean(0)-J[prev].mean(0))
            if i<24 or i>=111:
                q0[:3]+=J[i].mean(0)-J[prev].mean(0)
            q0[2]=max(q0[2],.782)
            q=solve(q0,J[i],8 if quick>.011 else 5,reg=.011,cost=10,margin=.0009,tips=1.6,bias=.004)
            track[i]=q
            X=fk(q)
            err=np.linalg.norm(J[i]-X,axis=1)*1000
            co=[(c.dist,m.geom(c.geom2).name.removeprefix('left_')) for c,_,_ in contacts()]
            nearest=min(co) if co else (1,'')
            print(i,'err %4.1f %4.1f tipdist'%(err.mean(),err[tipp].mean()),np.rint(err[tipp]).astype(int),'coll %5.2f'%(nearest[0]*1000),nearest[1])
            if i in [0,22,35,50,77,108,115,128]:describe(q,J[i],i)
    np.save('track.npy',track)
if __name__=='__main__':generate()
