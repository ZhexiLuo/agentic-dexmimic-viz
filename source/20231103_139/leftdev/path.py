from hold import *
def blend(a,b,t):
    return a*(1-t)+b*t
def norm(x):
    return np.linalg.norm(x,axis=-1)
def path(pos=0,neg=0):
    scene(0)
    m.geom_margin[:]=.0012
    m.opt.disableflags=0
    hold=np.load('hold.npy')
    mid=world(hold[1],pp[0],rr[0])
    early=world(hold[2],pp[0],rr[0])
    enter=world(start,pp[0],rr[0])
    track=np.empty((132,29))
    center=cubic_poses=np.stack([keypoints(Jlocal[i],0) for i in range(132)])
    keys={31:enter,34:early,41:mid,100:mid,104:early,109:enter}
    for i in [28,25,22]:
        q=keys[min(keys)].copy()
        q[:3]+=rr[0].apply([0,.022,0])
        goal=keypoints(Jlocal[i],0)
        q=solve(q,goal,14,reg=.02,cost=6,margin=.001,tips=1.5,bias=.003)
        keys[i]=q
    for i in range(21,-1,-1):
        q=keys[i+1].copy()
        q[:3]+=J[i].mean(0)-J[i+1].mean(0)
        q[2]=max(q[2],.782)
        q=solve(q,J[i],6,reg=.018,cost=6,margin=.001,tips=1.5,bias=.003)
        keys[i]=q
    for i in range(110,132):
        q=keys[i-1].copy()
        q[:3]+=center[i].mean(0)-center[i-1].mean(0)
        q[2]=max(q[2],.782)
        q=solve(q,center[i],8,reg=.015,cost=6,margin=.001,tips=1.5,bias=.003)
        keys[i]=q
    for i in range(132):
        a=max(k for k in keys if k<=i)
        b=min(k for k in keys if k>=i)
        q=keys[i].copy() if a==b else blend(keys[a],keys[b],(i-a)/(b-a))
        q[3:7]/=norm(q[3:7])
        track[i]=world(local(q,pp[0],rr[0]),pp[i],rr[i])
        X=fk(q)
        err=norm(X-center[i])
        if i>20 and i<117:
            print(i, np.round(err[tipp].mean()*1e3,1),np.round((center[i]-X)[tipp].mean(0)*1000,1),min([round(c.dist*1e3,1) for c,_,_ in contacts()]+[2]))
    np.save('seed.npy',track)
if __name__=='__main__':path()
