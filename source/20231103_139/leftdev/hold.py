from plan import *

start=np.array([-.187,.011,.027,-.61,.586,-.432,.312,.303,-.202,1.113,-.349,0,.605,.121,1.39,.01,.921,.058,.891,.494,.784,.007,.866,.749,.104,.42,.004,1.569,0])
start[3:7]/=np.linalg.norm(start[3:7])
def fixed_goal():
    goal=Jlocal[42:102].mean(0)
    goal[tipp]=np.array([[-39,15,83],[-52,-23,28],[-72,-21,17],[-79,-21,3],[-84,-17,-14]])*.001
    return goal
def graspcheck(q):
    x=(fk(q)-pp[0])@rr[0].as_matrix()
    e=np.linalg.norm(Jlocal[:,tipp]-x[tipp],axis=-1).mean(1)*1e3
    print('fit 35-105',np.round(e[35:106:5],1),'max',e[35:106].max(),'mean',e[35:106].mean())
    print('q',np.round(local(q,pp[0],rr[0]),4))
    print('x',np.round(x[tipp]*1000).astype(int))
    print('contacts',[(m.geom(c.geom1).name,m.geom(c.geom2).name,round(c.dist*1000,1)) for c,_,_ in contacts() if c.dist<.001 and min(c.geom)<m.body(leftb+1).geomadr[0]])
def setup():
    scene(0)
    m.geom_margin[:]=.0012
    m.opt.disableflags=0
    q=world(start,pp[0],rr[0])
    graspcheck(q)
    qs=[]
    for name,target in [('manual',fixed_goal()),('ref',Jlocal[48:100].mean(0)),('34',Jlocal[34])]:
        q=world(start,pp[0],rr[0])
        q=solve(q,keypoints(target,0),24,reg=.006,cost=10,margin=.001,tips=2.0,bias=.003)
        q=solve(q,keypoints(target,0),12,reg=.011,cost=17,margin=.0007,tips=1.3,bias=.002)
        print(name)
        graspcheck(q)
        describe(q,keypoints(target,0))
        qs.append(local(q,pp[0],rr[0]))
    np.save('hold.npy',qs)
if __name__=='__main__':setup()
