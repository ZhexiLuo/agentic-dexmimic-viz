from report import *
def load_run(run):
 file=Path('states'+run+'.npy')
 if file.exists():return np.load(file)
 data=np.stack([s[::10] for s in read(run)])
 np.save(file,data)
 return data
def markers(s):
 y=np.empty((*s.shape[:2],21,3))
 for i,j in np.ndindex(*s.shape[:2]):
  d.qpos[:]=s[i,j]
  mj.mj_kinematics(m,d)
  y[i,j]=d.xpos[ids]
 return y
def corr(i):
 goal=(ref[i]-x[i])*1000
 points=loc[i].inv().apply(pts)
 hands=(Y[:,i]-x[i])*1000
 rel=rot(S[:,i])*r[i].inv()
 objs=np.einsum('nij,kj->nki',rel.as_matrix(),points)+(S[:,i,None,:3]-x[i])*1000
 def fun(z,info=False):
  R=Rot.from_rotvec(z[3:]/100)
  A=R.as_matrix().T
  err=np.linalg.norm(hands@A+z[:3]-goal,axis=-1)
  surf=np.linalg.norm(objs@A+z[:3]-points,axis=-1).mean(1)
  val=np.stack([err.mean(1),err[:,T].mean(1),surf,(R*rel).magnitude()*57.3],1)
  if info:return val.max(0)
  weights=[39,29,48,28]
  cost=np.sum((val/weights)**18)/len(S)
  loss=.00011*np.sum(z**2)+cost
  return loss
 z=minimize(fun,np.zeros(6),method='BFGS',options=dict(maxiter=30)).x
 return z,fun(z,True),fun(np.zeros(6),True)
def apply_corr(ps,z):
 out=ps.copy()
 t=np.arange(1601)/10
 root=CubicSpline(np.arange(161),x)(t)
 vec=CubicSpline(np.arange(161),z)(t)
 R=Rot.from_rotvec(vec[:,3:]/100)
 out[:,:3]=root+R.apply(ps[:,:3]-root)+vec[:,:3]*.001
 out[:,3:7]=(R*rot(ps)).as_quat(scalar_first=True)
 return out
def optimize(run):
 global S,Y
 S=load_run(run)
 Y=markers(S)
 with mp.Pool(5) as pool:
  z,after,prior=map(np.array,zip(*pool.map(corr,range(161))))
 np.savez('corr'+run,z=z,after=after,prior=prior)
 for i in [0,10,14,17,19,22,23,24,25,27,29,30,32,34,38,41,45,60,90,110,116,*range(119,147),155]:
  print(i,prior[i].round(1),after[i].round(1),z[i].round(1))
 print('prior',prior.max(0),prior.argmax(0),'after',after[23:125].max(0),after[23:125].argmax(0)+23)
if __name__=='__main__':
 optimize(sys.argv[1])
