from lift import *
def contacts(state):
    for i,row in enumerate(state):
        data.qpos[:]=row
        mj.mj_forward(model,data)
        pairs=set()
        for ct in data.contact:
            a1,a2=sorted(ct.geom)
            if (2<=a1<=24 and a2<=49) or (25<=a1<=49 and a2>49):pairs.add((a1,a2))
        if pairs and i%2==0:print(i,sorted(pairs)[:6],np.round(row[7:10],3))
def plan(q,rx,ry,rz,dx,dy,dz,lshift):
    cur=q.copy()
    phase=ramp(39,47)*ramp(89,81)
    rotvec=phase[:,None]*[rx,ry,rz]
    turn=Rot.from_rotvec(rotvec)
    anchor=refs[1][:,tips].mean(1)
    cur[:,29:32]=anchor+turn.apply(q[:,29:32]-anchor)+phase[:,None]*np.array([dx,dy,dz])*.001
    cur[:,32:36]=quat(turn*rot(q[:,32:36]))
    cur[:,0]-=.001*lshift*ramp(34,46)*ramp(92,85)
    return cur
def find():
    q=np.load(base/'pick0.npz')['q']
    rng=np.random.default_rng(174)
    winners=[]
    for i in range(64):
        vals=rng.uniform([-.06,-.15,-.22,-3,-5,-1,0],[.15,.03,.14,5,2,6,9])
        cur=plan(q,*vals)
        pos=trajectory(cur.copy())
        v,e=feed(pos)
        cmd=controls(pos,v,e)
        st=simulate_plan(pos,cmd)
        errors=compact(st)
        ratios=errors/[40,40,30,30,44,30,30]
        score=ratios.max()+np.maximum(ratios-.86,0).mean()*3
        print('option',i,round(score,3),errors.max(0).round(1),vals.round(3),flush=True)
        if len(winners)<3 or score<max(winners)[0]:
            name=f'avoid{i}'
            np.savez(base/(name+'.npz'),q=cur,pos=pos,cmd=cmd,state=st)
            winners.append((score,name))
            winners=sorted(winners)[:3]
        if i>=12 and len(winners)==3 and winners[-1][0]<1:break
    print('selected',winners,flush=True)
    for j,(score,name) in enumerate(winners):
        print('testing',name,flush=True)
        if official(f'd{j}',name)==5:break
if __name__=='__main__':find()
