from dip import *
v=np.load("tight.npz")
start=v['initial']
base=v["targets"]
cut=121
states=list(pool.map(lambda e:cache(e,base,start,cut),envs))
cs=[]
for z in range(10,61,5):
 y=base.copy()
 y[:,0,2]+=np.interp(tt,[121,122,126,129,134],[0,z,z,0,0])*.001
 cs.append(padded(start,y))
out=batch(cs,states,cut,145)
for i,o in enumerate(out):
 M,T=assess(o,cut)
 print(i,M.max((0,1)).round(2))
np.savez("clear20",initial=start,targets=cs[2])
