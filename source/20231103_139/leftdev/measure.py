from approach import *
from cem import candidate,objective
new=shift_track(np.load('shift.npy'))
x,a,_=build(new)
def evaluate(klist):
    for k in klist:
        tr=Trial(k,x,a,cut=810)
        for j,act in enumerate([a,build(candidate(np.load('result2.npy'),new))[1]]):
            out=tr(act)
            print(k,j,end=' ');perf(out)
            for i in [70,85,98,104,109,112]:
                diff=rr[i].inv().apply(out[i,7:10]-pp[i])*1000
                yaw=(rr[i].inv()*rot(out[i,10:14])).as_rotvec(degrees=True)
                print(i,np.rint(diff).astype(int),np.rint(yaw).astype(int),np.rint(stats(out)[i]).astype(int))
            np.save(f'v{k}_{j}.npy',out)
if __name__=='__main__':evaluate(range(5))
