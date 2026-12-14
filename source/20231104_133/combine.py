from dip import *
a0=np.load('s3.npz')
base=a0['targets']
start=a0['initial']
cs=[dip(base,*args,width=3.2) for args in [(12,15,-9),(10,14,-11),(12,10,-10),(14,13,-9),(12,14,-5),(10,12,-7),(13,10,-6),(10,15,-8),(8,13,-10),(10,10,-9)]]
states=list(pool.map(lambda e:cache(e,base,start,27),envs))
out=batch(cs,states,27,145)
cost=[]
for i,V in enumerate(out):
 M,tip=assess(V,27)
 r=M/[40,40,30,30,50,30,50,30]
 print(i,M.max((0,1)).round(2),r.max((1,2)).round(3))
 cost.append(r.max()+r.max((1,2)).mean())
idx=np.argmin(cost)
print(idx)
report(out[idx][:,72:105],99)
np.savez('mix',initial=start,targets=cs[idx])
