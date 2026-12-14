from place import *
import progress
def placing(inp):
    u,i=inp
    out=r.simulate(inp)
    v=measure(out,r.start)
    angle,tip,hand,e,c=v.T
    l=np.maximum(v[:,:4]-[21,24,33,32],0)*[.85,1.6,.9,.7]
    excess=np.maximum(v[:,:4]-[28,28,38,43],0)*[1,1.6,.9,.8]
    drift=np.linalg.norm(out[0][-1,:3]-p[r.start+len(v)-1])*1000
    return .5*l.max(0).sum()+.85*excess.max()+l.sum(1).mean()+.08*(e.mean()+angle.mean()+tip.mean()+drift)+.025*np.max(out[2])
if __name__=='__main__':
    progress.job=placing
    args=sys.argv
    u=np.load(args[1])
    for j,spec in enumerate(args[3:]):
        nodes,amp,end,num=spec.split(':')
        u=segment(u,args[2]+str(j),list(map(int,nodes.split(','))),15,float(amp),int(end),int(num),seed=394+j)
