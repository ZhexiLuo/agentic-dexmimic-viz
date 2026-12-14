from adjust import *

def leftfit(q,state,amount):
    q=q.copy()
    for i in range(41,81):
        data.qpos[:]=state[i]
        mj.mj_kinematics(model,data)
        actual=data.xpos[bodies[0]]
        delta=refs[0][i]-actual
        size=np.linalg.norm(delta[tips],axis=-1).mean()
        if size<.022:continue
        current=q[i,:29]
        x=np.r_[current[:3],rot(current[3:7]).as_rotvec(),current[7:]]
        goal=fk(x,0)
        gain=amount*np.clip((size-.022)/.007,0,1)
        goal[tips[2:]]+=delta[tips[2:]]*gain
        goal[tips[0]]+=delta[tips[0]]*.25*gain
        goal[tips[1]]+=delta[tips[1]]*.2*gain
        weights=np.ones(21)
        weights[tips]=3
        reg=np.r_[[3]*3,[.15]*3,[.035]*22]
        q[i,:29]=qpose(fit(x,0,goal,weights,reg,7))
    return q

def run():
    track=np.load(base/'adj1.npz')
    q=track['q']
    state=track['state']
    for j,rate in enumerate([.85,1.4,1.9]):
        attempt(leftfit(q,state,rate),f'left{j}')
if __name__=='__main__':run()
