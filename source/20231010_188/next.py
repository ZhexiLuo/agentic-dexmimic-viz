from iter import *
def next_plan(src,dest,mode):
    ps,u=get(src)
    t=np.arange(161)
    z=np.load('corr'+src+'.npz')['z'].copy()
    mask=smoothstep((t-21)/5)*smoothstep((145-t)/5)
    mask*=.86-.35*smoothstep((t-47)/10)*smoothstep((116-t)/10)
    z[130:,2]*=.55
    z[138:]*=.48
    z[135:141,0]-=[2,4,6,6,3,1]
    z[135:141,2]+=[1,1,2,3,3,2]
    z=smooth(z*mask[:,None],1.1,axis=0)
    z[:21]=0
    z[35:43,0]+=.5
    ps,u=apply_mod(ps,u,z)
    tt=np.arange(1601)/10
    if mode=='bend':
        dq=slide(0,4,0,0)
        u[:,7:]=np.clip(u[:,7:]+(smoothstep((tt-137)/4)*smoothstep((145-tt)/3))[:,None]*dq,lo,hi)
    save2(dest,ps,u)
if __name__=='__main__':next_plan(*sys.argv[1:])
