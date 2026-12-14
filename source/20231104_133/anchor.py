from sim import *
keys=np.load('keys.npy')
def pins(h,u,c):
 pos=fk(h,u)
 mj.mj_fwdPosition(m,a)
 anchors=[]
 for f,(goal,w) in c.items():
  ft=np.empty(6)
  def closest(g):
   d=mj.mj_geomDistance(m,a,3+h,g,.02,ft)
   return d,ft[3:].copy()*1000
  d,pt=min([closest(g) for g in gids(h,f)],key=lambda x:x[0])
  b=base[tips[f]-1]+34*h
  r=a.xmat[b].reshape(3,3).copy()
  # Three points per fingertip determine the pad orientation.
  pts=np.array([[0.,0.,0.],[10.,0.,0.],[0.,0.,10.]])+pt
  anchors.append((b,(pts-a.xpos[b]*1000)@r,pts,np.sign(goal[1])))
 return anchors

def grip_constraint(anchors,weight,gap,z):
 def pin(h,u,add):
  for b,local,pts,sgn in anchors:
   now=local@a.xmat[b].reshape(3,3).T+a.xpos[b]*1000
   J=jac(h,now,[b]*3)
   add(J[0],pts[0]-now[0]+[0,sgn*gap,z],50)
   add((J[1:]-J[0]).reshape(-1,28),((pts[1:]-pts[0])-(now[1:]-now[0])).ravel(),weight)
 return pin

def refine(args):
 h,idx,weight=args
 V=keys[h].copy()
 u=V[idx].copy()
 anchor=pins(h,u,contacts(h,idx))
 poses=[]
 for i in [idx,57,66,73,86,99,107,115,120,125,130,135]:
  j,floor,c=objective(h,i)
  if i>=125:c=None
  pin=grip_constraint(anchor,weight,max(0,(i-118)*1.55),max(0,(i-118)*1.6)) if i<=125 else None
  u=solve(h,j,u,n=30,prev=u,contact={} if i>125 else {f:(g,0) for f,(g,w) in contacts(h,i).items()},avoid=True,floor=floor,reg=1,anchor=pin)
  poses.append((i,u))
 u=V[idx].copy()
 for i in sorted(set([idx-4,37,33,28,24,20]),reverse=True):
  if i>=idx:continue
  j,floor,c=objective(h,i)
  pin=grip_constraint(anchor,weight,gap[i],lift[i]) if i>=28 else None
  u=solve(h,j,u,n=30,prev=u,contact={f:(g,0) for f,(g,w) in c.items()},avoid=True,floor=floor,reg=1,anchor=pin)
  poses.append((i,u))
 poses.sort(key=lambda x:x[0])
 knots=np.array([i for i,_ in poses])
 vals=align(np.array([v for _,v in poses]))
 from scipy.interpolate import PchipInterpolator
 x=PchipInterpolator(knots,vals)(np.arange(146))
 for i in range(15,139):
  f=np.interp(i,[15,24,130,139],[0,1,1,0])
  if x[i,3:7]@V[i,3:7]<0:x[i,3:7]*=-1
  V[i]+=f*(x[i]-V[i])
  V[i,3:7]/=norm(V[i,3:7])
 np.save(f"grip{h}_{idx}_{weight}",V)
 errors=[]
 for i in range(32,127):
  pos=fk(h,V[i])
  j,floor,c=objective(h,i)
  e=norm(pos-j,axis=1)
  errors.append([e.mean(),e[tips].mean()])
 E=np.array(errors)
 print(args,E.max(0).round(1),E.argmax(0)+32,'stages',E[[6,23,42,68,80,89]].round().astype(int).ravel(),flush=True)

def load(i,j,lw,rw):
 return np.array([np.load(f"grip0_{i}_{lw}.npy"),np.load(f"grip1_{j}_{rw}.npy")])
if __name__=='__main__':
 from multiprocessing import Pool
 with Pool(6) as pool:pool.map(refine,[(h,i,w) for h,I in enumerate([[44,50,55],[39,42,45]]) for i in I for w in [8,20,45]],chunksize=1)
