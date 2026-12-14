from sim import *
def look(out, start=20,end=51,step=2):
    for i in range(start,end,step):
        state=out[i]
        x=state[43:].reshape(21,3)
        base=state[7:10]
        orientation=rot(state[10:14])
        X=orientation.inv().apply(x-base)
        Y=orientation.inv().apply(J[i]-base)
        d.qpos[:14]=state[:14]
        fk(state[14:43])
        co=sorted(set((m.geom(c.geom1).name.split('_')[-1],m.geom(c.geom2).name[5:],round(c.dist*1000,1)) for c,b1,b2 in contacts() if min(b1,b2)<leftb and c.dist<0))
        print(i,'obj',np.round(base*1e3,2),np.round(quat(orientation),4),'contacts',co)
        print('x',np.round(X[tipp]*1e3).astype(int).tolist(),'y',np.round(Y[tipp]*1e3).astype(int).tolist())
if __name__=='__main__':
    look(np.load('sim.npy'))
