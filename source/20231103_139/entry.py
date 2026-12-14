from trial import *
def align(x,target):
 a=fk(x)
 idx=[0,5,9,13,17]
 ra=Rot.align_vectors(target[idx]-target[0],a[idx]-a[0])[0]
 return np.r_[target[0],quat(ra*rot(x[3:7])),x[7:]]
def away(i,x):
 d.qpos[:14]=rest
 def cb(A,B,it):
  avoid(A,B,it,2.,4.)
  clash(A,B,it)
 weights=np.ones(21)
 weights[fingers]=2
 ta=h[i].copy()
 ta[:,2]=np.maximum(ta[:,2],.765)
 return solve(x,ta,weights,12,12,cb)
def begin():
 x=world(x0)
 x[7:]=np.r_[[.8,0,.45,0,.32],np.tile([.1,0,.26,.1],3),[.04,.2,0,.28,.12]]
 points={}
 for rng in [range(0,23,2),range(131,111,-2)]:
  xx=align(x,h[rng[0]])
  xx[2]+=.07
  for i in rng:
   xx=away(i,xx)
   points[i]=xx.copy()
   err=np.linalg.norm(fk(xx)-h[i],axis=1)*1e3
   print(i,np.round([err.mean(),err[fingers].mean()]),'pose',inv(xx,po,ro)[:7].round(3),'tips',local(fk(xx)[fingers],po,ro).round().astype(int).tolist())
 np.savez('entry',**{str(i):x for i,x in points.items()})
def spread(z):
 ta=fk(z).copy()
 weights=np.ones(21)
 weights[fingers]=5
 ta[fingers]+=ro.apply([[0,.009,.005],[0,-.007,.003],[0,-.004,.002],[0,-.002,.002],[0,-.002,.002]])
 return solve(z,ta,weights,15,12)
if __name__=='__main__':
 begin()
 print('spread')
 describe(spread(z))
