from sim import *
from scipy.optimize import minimize
def grasp_force(x,grip=16,verbose=False,grav=2.45,fric=.55):
 m.geom_margin[gm]=.0035
 fk(x)
 contacts={}
 for c in d.contact:
  i,j=sorted(c.geom)
  if i not in tool or j<107:continue
  if j not in contacts or c.dist<contacts[j].dist:contacts[j]=c
 m.geom_margin[gm]=0
 gs=sorted(j for j,c in contacts.items() if c.dist<.002)
 cols=[]
 tau=[]
 for j in gs:
  c=contacts[j]
  f=c.frame.reshape(3,3)*(1 if c.geom1==j else -1)
  pos=c.pos-p[0]
  if verbose: print(j,round(c.dist*1000,2),np.round(r[0].inv().apply(pos)*1000,2),r[0].inv().apply(f[0]).round(2))
  cols.extend(np.c_[f, np.cross(pos,f)*20])
  tau.extend(f@jac(m.geom_bodyid[j],c.pos)[:,6:])
 kp=m.actuator_gainprm[-22:,0]
 A=np.array(cols).T
 T=np.array(tau).T
 a=np.array([(j in [115,117]) for j in gs]).astype(float)
 mass=np.array([0,0,grav,0,0,0])
 I=np.eye(len(gs)*3)
 H=I.copy()
 H[::3]*=.4
 H[::3]*=np.array([.65 if j in [115,117] else 1. for j in gs])[:,None]
 B=np.vstack([A*60,H,np.array([a@I[::3]])*10])
 y=np.r_[mass*60,np.zeros(len(gs)*3),grip*10]
 maxtq=m.jnt_actfrcrange[-22:,1]*.95
 lb=np.maximum((lo-x[6:])*kp,-maxtq)
 ub=np.minimum((hi-x[6:])*kp,maxtq)
 def fun(v):
  f=v.reshape(-1,3)
  pen=np.maximum(0,np.linalg.norm(f[:,1:],axis=1)-fric*f[:,0])
  tq=T@v
  sat=tq-np.clip(tq,lb,ub)
  err=B@v-y
  g=np.c_[np.full(len(f),-fric),f[:,1:]/(np.linalg.norm(f[:,1:],axis=1,keepdims=True)+1e-9)]
  return np.sum(err**2)+np.sum(pen**2)*600+np.sum(sat**2)*4e5,2*(err@B+(pen[:,None]*g).ravel()*600+4e5*sat@T)
 sol=minimize(fun,np.zeros(len(gs)*3),jac=True,method='BFGS',options={'gtol':1e-5})
 F=sol.x
 tq=T@F
 u=x[6:]+np.clip(tq,lb,ub)/kp
 if verbose:print('F',np.c_[gs,F.reshape(-1,3)].round(2),'err',A@F-mass,'torque',tq.round(2),'cost',sol.fun)
 return u
if __name__=='__main__':
 import time
 for name in ['deep','grasp']:
  x=np.load(name+'.npz')['x']
  u=grasp_force(x,20,True,grav=1.8,fric=.65)
  now=time.time()
  errors,states=trial(x,u,start=260,stop=1020)
  print('took',time.time()-now,'max',errors[5:].max(0))
