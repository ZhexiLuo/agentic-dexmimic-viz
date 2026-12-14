from look import *
from scipy.interpolate import PchipInterpolator as Pchip
track0=np.load('seed.npy')
hold=np.load('hold.npy')
stable=np.load('sim.npy')[20,7:14]
def curve(pairs):
    t=np.arange(132)
    return Pchip([x[0] for x in pairs],[x[1] for x in pairs],axis=0)(np.clip(t,pairs[0][0],pairs[-1][0]))
def newtrack(x=0,y=0,z=0,b=0,seq=None):
    track=track0.copy()
    base=np.array([local(t,pos,ori) for t,pos,ori in zip(track0,pp,rr)])
    h=hold[1].copy()
    e=start.copy()
    adj=rr[0].inv().apply(stable[:3]-pp[0])
    rel=rr[0].inv()*rot(stable[3:])
    approach=world(e,adj+np.array([x,y,z])*.001,rel)
    def shift(q,x,y,z):
        q=q.copy()
        q[:3]+=np.array([x,y,z])*.001
        return q
    close=hold[2]
    if seq is None:
        seq=[(19,base[19]),(21,base[21]),(23,shift(approach,-6,78,-9)),(25,shift(approach,-2,43,0)),(28,shift(approach,0,20,0)),(31,approach),(34,shift(approach,0,-7,4)),(42,shift(h,b,0,16)),(59,shift(h,b,0,16)),(68,shift(h,b,0,9)),(86,shift(h,b,0,9)),(100,shift(h,b,0,14)),(105,shift(close,0,0,10)),(109,base[110]),(112,base[112]),(114,base[114])]
    tt=curve(seq)
    for i in range(seq[0][0],seq[-1][0]+1):
        track[i]=world(tt[i],pp[i],rr[i])
    return track
def tryonce(track,verbose=0,seed=0,**kw):
    x,a,sm=actions(track,**kw)
    out=roll(x,a,lag=-1,seed=seed)
    report(out,verbose,sm)
    return out
if __name__=='__main__':
    for k,params in enumerate([(0,0,0),(-3,0,-3),(3,0,-3),(2,-5,0),(3,-8,-3),(0,-5,-4)]):
        print(params)
        track=newtrack(*params)
        out=tryonce(track,int(k==0)*2)
        np.save(f'test{k}.npy',out)
        if k==0:look(out,21,45,2)
