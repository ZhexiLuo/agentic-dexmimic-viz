from tune import *
import subprocess
import json
def scoring(name):
    folder=Path((base/'logs'/name).read_text().strip())
    rows=[]
    for i in range(100,105):
        d=folder/'reports/scores'/f'seed-{i}'
        metrics=json.loads((d/'metrics.json').read_text())
        z=np.load(d/'frame_metrics.npz')
        ratios=np.column_stack([z['hand_keypoint_error_m']/.04,z['fingertip_error_m']/.03,z['object_surface_error_m']/.05,z['orientation_error_rad'].reshape(120,-1)/np.deg2rad(30)])
        print(name,i,metrics['success'],np.round(ratios.max(0),2),ratios.argmax(0),str(metrics.get('first_violation'))[:110],flush=True)
        rows.append(metrics['success'])
    return sum(rows)
def optimize():
    raw=np.load(base/'adj1.npz')
    q=raw['q']
    state=raw['state']
    window=ramp(44,49)*ramp(59,53)
    q[:,:29]=blend(q[:,:29],leftfit(q,state,1.25)[:,:29],window)
    best=1e3
    candidates=[]
    for i,(dx,dy,dz,angle) in enumerate([(0,0,0,0),(.004,0,.003,0),(.002,-.002,.004,.06),(.004,-.002,0,.1),(.002,.002,.003,.12),(.0,0,.004,.16),(.004,-.001,.003,.17),(.007,-.003,.004,.2),(.002,0,.006,.21),(-.002,-.002,.002,.12),(.004,0,0,.22),(.003,-.003,.003,.26)]):
        cur=q.copy()
        active=ramp(36,47)*ramp(91,82)
        turn=Rot.from_rotvec(active[:,None]*[0,angle,0])
        anchor=refs[1][:,tips].mean(1)
        cur[:,29:32]=anchor+turn.apply(q[:,29:32]-anchor)+active[:,None]*[dx,dy,dz]
        cur[:,32:36]=quat(turn*rot(q[:,32:36]))
        name='pick'+str(i)
        st=attempt(cur,name)
        errors=compact(st)
        ratios=errors/[40,40,30,30,45,30,30]
        score=np.maximum(ratios-.96,0).max()+np.maximum(ratios-.94,0).mean()*4
        print('candidate',name,score,errors.max(0).round(1),flush=True)
        candidates.append((score,name))
    return sorted(candidates)
def official(name,candidate):
    with (base/'logs'/(name+'run')).open('w') as log:
        subprocess.run(['bash',str(base/'batch.sh'),name,candidate],stdout=log,stderr=subprocess.STDOUT,check=True)
    return scoring(name)
if __name__=='__main__':
    candidates=optimize()
    print('ranking',candidates,flush=True)
    for i,(score,name) in enumerate(candidates[:3]):
        print('evaluate',name,flush=True)
        if official(f'b{5+i}',name)==5:break

