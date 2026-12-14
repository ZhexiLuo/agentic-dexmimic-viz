from release import *

def rev(x=-2,y=0,z=-2,dx=-1,dy=-2,dz=0,t1=104,t2=108,t3=111,bx=0,by=0,bz=0,thumb=.3,wa=1,mode=0):
    track=design(x,y,z)
    base=np.array([local(t,pos,ori) for t,pos,ori in zip(track0,pp,rr)])
    def shift(q,x,y,z):
        q=q.copy()
        q[:3]+=np.array([x,y,z])*.001
        return q
    e=start.copy()
    h=hold[1].copy()
    e[7:12]=[-.03,-.3,1.04,.15,0]
    adj=rr[0].inv().apply(stable[:3]-pp[0])
    rel=rr[0].inv()*rot(stable[3:])
    u=world(e,adj*.3,rel**.5)
    u=shift(u,dx,dy,dz)
    u[10]+=thumb-.3
    hc=shift(h,0,0,14)
    hm=blend(hc,u,.55)
    hm[7:12]=u[7:12]
    hm[:3]+=np.array([bx,by,bz])*.001
    turn=shift(u,0,5,-2)
    tip=shift(u,3,43,-12)
    end=shift(u,2,80,-65)
    end[7:]=base[114,7:]*.8+u[7:]*.2
    end[10]=.02
    end[7]=.1
    tail=[(t3+3,base[115]),(117,base[117])]
    if mode==1:tail=[(t3+2,base[114]),(117,base[117])]
    if mode==2:tail=[(t3+2,end),(117,base[117])]
    seq=[(96,hc),(100,hc),(t1,hm),(t2,turn),(t3,tip),*tail]
    tt=curve(seq)
    for i in range(96,118):
        track[i]=world(tt[i],pp[i],rr[i])
    return track

if __name__=='__main__':
    for k,params in enumerate([{},dict(mode=1),dict(mode=2),dict(mode=1,thumb=.45),dict(mode=1,t1=103,t2=107,t3=110),dict(mode=1,dx=2,dz=-4),dict(mode=1,dy=5,dz=-5),dict(mode=1,dx=-3,dz=-4)]):
        print(k,params)
        track=rev(**params)
        out=tryonce(track,int(k==0)*4)
        np.save(f'rev{k}.npy',out)
        if k==0:look(out,103,117,2)
