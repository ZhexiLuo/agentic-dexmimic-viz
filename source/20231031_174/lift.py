from sweep import *

def candidate(q,angle,dx,dz,rate):
    cur=q.copy()
    active=ramp(39,47)*ramp(91,82)
    turn=Rot.from_rotvec(active[:,None]*[0,-angle,0])
    anchor=refs[1][:,tips].mean(1)
    cur[:,29:32]=anchor+turn.apply(q[:,29:32]-anchor)+active[:,None]*[dx,0,dz]
    cur[:,32:36]=quat(turn*rot(q[:,32:36]))
    cur[:,:29]=blend(np.load(base/'adj1.npz')['q'][:,:29],q[:,:29],np.full(120,rate))
    return cur
def run():
    q=np.load(base/'pick0.npz')['q']
    best=[]
    for i,(angle,dx,dz,rate) in enumerate([
        (.08,0,0,.8),(.13,0,0,.8),(.16,0,0,.8),(.2,0,0,.8),(.25,0,0,.8),
        (.1,.003,.002,.9),(.15,.003,.001,.9),(.2,.003,.001,.9),(.25,.002,0,.9),
        (.07,-.002,0,.7),(.12,-.002,.001,.7),(.15,-.002,.002,.7),(.18,-.002,0,.7),
        (.12,0,-.003,.9),(.17,0,-.003,.9),(.22,0,-.003,.9)]):
        name=f'lift{i}'
        st=attempt(candidate(q,angle,dx,dz,rate),name)
        err=compact(st)
        ratios=err/[40,40,30,30,43,30,30]
        score=ratios.max()+np.maximum(ratios-.9,0).mean()*5
        print('rank',name,score,err.max(0).round(2),flush=True)
        best.append((score,name))
    print('top',sorted(best)[:4])
    for i,(score,name) in enumerate(sorted(best)[:3]):
        print('official',name,flush=True)
        if official(f'c{i}',name)==5:break
if __name__=='__main__':run()
