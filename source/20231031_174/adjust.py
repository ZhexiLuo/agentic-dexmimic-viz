from search import *
def correct(q,state,rate=.72):
    q=q.copy()
    points=[]
    for row in state:
        data.qpos[:]=row
        mj.mj_kinematics(model,data)
        points.append(data.xpos[np.array(bodies)])
    points=np.array(points)
    for k in [0,1]:
        j=k*29
        for i in frames:
            X=points[i,k]
            Y=refs[k][i]
            err=np.linalg.norm(X-Y,axis=-1)
            ratios=np.array([err.mean()/.036,err[tips].mean()/.026])
            scale=np.clip((ratios.max()-.91)*5,0,1)
            weights=np.ones(21)*np.exp(10*(ratios[0]-ratios.max()))
            weights[tips]+=4*np.exp(10*(ratios[1]-ratios.max()))
            weights/=(err+.007)
            weights/=weights.sum()
            r=Rot.align_vectors(Y-weights@Y,X-weights@X,weights)[0].as_rotvec()
            dpos=weights@(Y-X)
            if k==1 and 23<=i<=94:
                r=r*min(1,.125/(np.linalg.norm(r)+1e-6))
                dpos=dpos*min(1,.007/(np.linalg.norm(dpos)+1e-6))
            if k==0 and 23<=i<=95:
                dpos[0]*=.4
            turn=Rot.from_rotvec(rate*scale*r)
            q[i,j:j+3]+=rate*scale*dpos+turn.apply(q[i,j:j+3]-weights@X)-(q[i,j:j+3]-weights@X)
            q[i,j+3:j+7]=quat(turn*rot(q[i,j+3:j+7]))
    return q
def attempt(q,name):
    pos=trajectory(q.copy())
    v,e=feed(pos)
    cmd=controls(pos,v,e)
    state=simulate_plan(pos,cmd)
    np.savez(base/(name+'.npz'),pos=pos,v=v,cmd=cmd,state=state,q=q)
    summary([state])
    return state
if __name__=='__main__':
    seed=np.load(base/'best.npz')
    q=seed['q']
    print('start',seed['params'])
    summary([seed['state']])
    for i,rate in enumerate([.4,.75,1.0]):
        attempt(correct(q,seed['state'],rate),f'adj{i}')
