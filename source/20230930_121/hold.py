from grip import *
from scipy.optimize import lsq_linear
def design():
 x=np.load('grip.npy')
 x[7:12]=[1.55,-.3,.36,.22,.28]
 target=ref.copy()
 target[4]=p[0]+[-.036,-.031,.002]
 target[8]=p[0]+[.021,.048,.016]
 target[12]=p[0]+[.023,.043,-.003]
 target[16]=p[0]+[.024,.035,-.019]
 target[20]=p[0]+[.04,.008,-.028]
 w=np.ones(21)*.4
 w[tips]=4
 for margin in [.003,.002]:
  x=optimize(x,target,w,dict.fromkeys(fingers,0),margin,.003,200,.001,False,.0005)
 np.save('hold.npy',x)
 return x
def pads(x,debug=False):
 m.geom_margin[m.geom_bodyid>=37]=.004
 pts=fk(x)
 nearest={}
 for c,b1,b2 in cons():
  if min(b1,b2)!=1:continue
  k=m.body(b2).name.split('_')[1]
  if k not in nearest or nearest[k][0]>c.dist:nearest[k]=c.dist,c.pos.copy(),c.frame[:3].copy(),b2
 m.geom_margin[:]=0
 if debug:
  print('hold',x.round(4))
  print(np.c_[(pts-p[0])*1e3,(ref-p[0])*1e3].round(1))
  for name,(dist,pt,n,b) in nearest.items():print(name,m.body(b).name,round(dist*1e3,2),((pt-p[0])*1e3).round(1),n.round(2))
 return nearest
def squeeze(x,strength=6,debug=False):
 contacts=pads(x,debug)
 forces=[]
 basis=[]
 js=[]
 for name,(dist,pt,n,b) in contacts.items():
  f=p[0]+[.005,-.005,0]-pt
  f[2]*=.25
  f/=np.linalg.norm(f)
  forces.extend(strength*f*(1 if name=='thumb' else .36))
  y=(pt-d.xipos[1])/.04
  basis.append(np.vstack([np.eye(3),np.cross(y,np.eye(3)).T]))
  js.append(jac(b,pt)[:,6:])
 A=np.hstack(basis)
 init=np.array(forces)
 goal=np.array([0,0,1.5,0,0,0])
 F=init+A.T@np.linalg.solve(A@A.T,goal-A@init)
 tau=F@np.vstack(js)
 if debug:print('force',F.reshape(-1,3).round(2),'torques',tau.round(3))
 return tau/m.actuator_gainprm[-22:,0]
if __name__=='__main__':
 x=design()
 print('action',squeeze(x,6,True).round(3))
