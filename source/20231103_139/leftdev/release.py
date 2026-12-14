from test import *
def finger(tt,i,delta):
    tt=tt.copy()
    tt[i]+=delta
    return tt
def sample(track):
    for i in [99,103,106,108,110,112]:
        t=track[i]
        x=fk(t)
        a=rr[i].inv().apply(x[4]-pp[i])
        print('tip',i,np.round(a*1000).astype(int),'jac',np.round(rr[i].as_matrix().T@jac(ids[4],x[4])[:,6:11]*1000).astype(int).tolist())
def design(x=-2,y=0,z=-2,adj1=.17,adj2=.0,ox=-3,oy=4,oz=2,boost=.0,boost2=.0):
    track=newtrack(x,y,z)
    track[20:25,:3]+=curve([(19,[0.,0.,0.]),(22,[-.011,.003,-.005]),(25,[0.,0.,0.])])[20:25]
    track[34:42,:3]+=curve([(33,[0.,0.,0.]),(36,[.008,-.006,.008]),(42,[0.,0.,0.])])[34:42]
    offset=curve([(91,0),(99,1),(106,1),(110,0)])
    vals=curve([(97,0),(103,1),(108,1),(113,0)])
    for i in range(95,115):
        vel=vals[i]
        track[i,:3]+=rr[i].apply(np.array([ox,oy,oz])*.001)*vel
        track[i,7]+=adj1*vel
        track[i,8]+=adj2*vel
        track[i,9]-=boost*vel
        track[i,10]+=boost2*vel
    return track
def test(design):
    sample(design())
    for k,params in enumerate([{},dict(adj1=-.25),dict(adj1=.4),dict(adj1=0,adj2=.32),dict(adj1=0,adj2=-.28),dict(adj1=0,boost=.48),dict(adj1=0,boost2=.42)]):
        print(k,params)
        track=design(**params)
        out=tryonce(track,0)
        np.save(f'exit{k}.npy',out)
if __name__=='__main__':test(design)
