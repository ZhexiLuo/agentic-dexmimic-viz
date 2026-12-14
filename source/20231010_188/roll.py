from land import *
def delta_joint(p,shift,groups=[(0,5),(5,9),(9,13),(13,17),(17,22)]):
 fk(p)
 dq=np.zeros(22)
 for g,offset,(start,end) in zip(pads,shift,groups):
  mj.mj_jac(m,d,jac0,None,d.geom_xpos[g],m.geom_bodyid[g])
  J=U.T@jac0[:,-22:][:,start:end]*1000
  dq[start:end]=J.T@np.linalg.solve(J@J.T+60*np.eye(3),offset)
 return dq
def slide(thumb,fing,pp=0,shift=0):
 p=np.load('opt11.npz')['p']
 return delta_joint(p,[[0,0,thumb]]+[[shift,0,fing]]*2+[[shift,0,fing+pp]]*2)
def get(id):
 v=np.load('input'+id+'.npz')
 return v['ps'],v['u']
def mod(ps,u,dq,t0=27,t1=43,t2=137,t3=141):
 t=np.arange(len(u))/10
 v=u.copy()
 w=smoothstep((t-t0)/(t1-t0))*smoothstep((t3-t)/(t3-t2))
 v[:,7:]=np.clip(v[:,7:]+w[:,None]*dq,lo,hi)
 return ps,v
def sample_roll(par):
 thumb,fing,pp,shift=par
 ps,u=get('e4')
 dq=slide(*par)
 ps,u=mod(ps,u,dq,21,32)
 s=sim(ps[0],u[:635])
 v=analyze(s[::10],np.load('sim4.npy')[::10][:64])
 a=diagnose(s,verbose=False)
 return par,a[28:48].max(0).round(1),a[60].round(1),v[60].round(1)
def batch():
 params=[(i,j,0,0) for i in [0,-4,-8,-12] for j in [0,4,8,12]]+[(0,0,j,k) for j in [-8,0,8] for k in [3,-3]]
 with mp.Pool(6) as pool:
  for res in pool.imap(sample_roll,params):print(*res)
if __name__=='__main__':batch()
