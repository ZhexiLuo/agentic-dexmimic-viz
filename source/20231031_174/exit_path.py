from clearance import *

def withdraw(q,rx,ry,rz,dx,dy,dz):
    cur=q.copy()
    phase=ramp(65,75)*ramp(88,81)
    turn=Rot.from_rotvec(phase[:,None]*[rx,ry,rz])
    anchor=refs[1][:,tips].mean(1)
    cur[:,29:32]=anchor+turn.apply(q[:,29:32]-anchor)+phase[:,None]*np.array([dx,dy,dz])*.001
    cur[:,32:36]=quat(turn*rot(q[:,32:36]))
    return cur
def search_exit():
    q=np.load(base/'avoid0.npz')['q']
    rng=np.random.default_rng(310)
    choices=[]
    for i in range(24):
        params=rng.uniform([.015,-.08,-.09,0,-5,1],[.12,.035,.075,6,1,6])
        name=f'exit{i}'
        cur=withdraw(q,*params)
        st=attempt(cur,name)
        err=compact(st)[67:]
        ratios=err/[40,40,30,30,45,30,30]
        score=ratios.max()+np.maximum(ratios-.85,0).mean()*4
        print('exit score',name,round(score,3),params,err.max(0).round(2),flush=True)
        choices.append((score,name))
        if i>6 and sorted(choices)[2][0]<.98: break
    print('top',sorted(choices)[:4],flush=True)
    for j,(score,name) in enumerate(sorted(choices)[:4]):
        print('testing',name,flush=True)
        if official(f'ex{j}',name)==5:break
if __name__=='__main__':search_exit()
