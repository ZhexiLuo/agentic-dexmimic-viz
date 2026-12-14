from exit_path import *

def refine_release():
    states=list(unpack('ex0'))
    q=np.load(base/'exit2.npz')['q']
    dirs=[]
    for i in range(90,100):
        data.qpos[:]=states[0][i]
        mj.mj_kinematics(model,data)
        err=refs[1][i,tips]-data.xpos[bodies[1][tips]]
        dirs.append((err/np.maximum(np.linalg.norm(err,axis=1,keepdims=True),.002)).mean(0))
    direction=np.mean(dirs[4:7],0)
    direction/=np.linalg.norm(direction)
    print('release vector',direction,flush=True)
    options=[(.025,-.01,.005,1,-1,1.5,4),(.045,-.014,0,1,-2,2,5),(.035,0,-.025,1,-1,1,3),(.06,-.02,-.035,1,-1,2,5),(.035,-.016,0,1,-1,1,5)]
    for i,opt in enumerate(options):
        cur=withdraw(q,*opt[:6])
        cur[:,29:32]+=(ramp(87,94)*ramp(100,97))[:,None]*direction*opt[6]*.001
        state=attempt(cur,f'final{i}')
        print('try',i,opt,compact(state).max(0),flush=True)
        name=f'f{i}'
        if official(name,f'final{i}')==5:
            print('passed',name,flush=True)
            break
if __name__=='__main__':refine_release()
