from sim import *
def approach():
 x=np.load('pinch.npy')
 r=[0,9,12,14,16,18,20,22,25,27,110,113,115,117,119,121,123,126,135]
 out=[]
 for i in r:
  g=h[i].copy()
  if i in [0,9,12,123,126,135]:g[:,2]+=.010
  x1=fit(g,reg=.006,maxit=24)
  x1=opt(g,x1,it=25)
  a=setpose(x1)
  err=np.linalg.norm(a-h[i],axis=1)*1e3
  setup(x1)
  print(i,err.mean(),err[tips].mean(),min([c.dist*1000 for c in d.contact if max(c.geom)>=52] or [0]),x1[:6])
  out.append(x1)
  np.savez('approach.npz',ids=r,x=out)
if __name__=='__main__':approach()
