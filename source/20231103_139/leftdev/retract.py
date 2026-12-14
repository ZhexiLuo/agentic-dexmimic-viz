from fast import *

def finger_ik():
    scene(0)
    m.geom_margin[:]=.0015
    m.opt.disableflags=0
    grasp=hold[1].copy()
    q0=world(grasp,pp[0],rr[0])
    Y=rr[0].inv().apply(fk(q0)-pp[0])
    print('start');graspcheck(q0)
    X=Y.copy()
    qs=[]
    targets=[
     [[-37,30,85],[-52,-17,31],[-73,-26,15],[-77,-26,-1],[-79,-26,-17]],
     [[-40,34,86],[-52,-12,30],[-62,-26,12],[-63,-26,-5],[-69,-26,-22]],
     [[-42,40,86],[-52,-2,29],[-57,-12,12],[-59,-12,-5],[-63,-12,-22]],
     [[-47,46,83],[-52,13,29],[-56,7,12],[-57,7,-5],[-59,9,-22]],
     [[-45,55,68],[-51,31,24],[-54,26,7],[-56,26,-10],[-59,26,-27]],
     [[-46,64,42],[-52,46,10],[-52,46,-7],[-53,46,-24],[-54,46,-41]],
     [[-48,69,17],[-46,61,-6],[-45,61,-23],[-45,61,-40],[-46,66,-57]],
    ]
    for i,tips in enumerate(targets):
        X[tipp]=np.array(tips)*.001
        target=keypoints(X,0)
        q0=solve(q0,target,22,reg=.016,tips=3.6,cost=15,margin=.0013,bias=.003)
        q0=solve(q0,target,8,reg=.012,tips=2,cost=15,margin=.0012,bias=.003)
        graspcheck(q0)
        qs.append(local(q0,pp[0],rr[0]))
        X=rr[0].inv().apply(fk(q0)-pp[0])
        X[:-1]+=(X[tipp].mean(0)-Y[tipp].mean(0))*.17
        Y=X.copy()
    np.save('extraction.npy',qs)
def exit_path(v=None, track=None):
    if track is None:track=rev(mode=1,dx=2,dz=-4)
    if v is None:v=np.zeros(15)
    v=np.array(v)
    q=np.load('extraction.npy')
    tail=np.stack([local(track[i],pp[i],rr[i]) for i in range(132)])
    fs=[94,98,101,104,106.5,108.5,110,111,112.5,115,118,120]
    qs=[tail[94],tail[98],*q,tail[115],tail[118],tail[120]]
    for j in range(1,len(qs)):
        if qs[j][3:7]@qs[j-1][3:7]<0: qs[j][3:7]*=-1
    vals=curve([(94,[0,0,0,0]),(99,[*v[:3],0]),(104,[*v[3:6],v[12]]),(109,[*v[6:9],v[13]]),(112,[*v[9:12],v[14]]),(116,[0,0,0,0])])
    tt=Pchip(fs,qs,axis=0)(np.arange(132)+vals[:,3])
    shift=curve([(94,[0,0,0]),(98,[0,0,12]),(103,[-4,0,11]),(108,[-4,0,7]),(112,[-3,0,2]),(115,[0,0,0])])
    tt[:,:3]+=(shift+vals[:,:3])*.001
    tr=track.copy()
    for i in range(95,119):
        tr[i]=world(tt[i],pp[i],rr[i])
    return tr
if __name__=='__main__':
    finger_ik()
    batch(exit_path(),n=5,save='ex',start=.003)
    look(np.load('ex0.npy'),101,117,2)
