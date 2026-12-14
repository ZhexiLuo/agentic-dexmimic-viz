from build import *
def lift(i=1,n=14,rot=(8,4,12),sw=.5,off=101,op=.48,shift=(0,0,0),free=0):
 x=np.load(f'g{i}.npy')
 tau=preload(x,n)
 tau[5:9]*=sw*2
 tau[9:13]*=2-2*sw
 t=np.arange(1351)/10
 def curve(keys,vals):return PchipInterpolator(keys,vals)(t)
 f=curve([0,27,30,34,off-3,off+1,off+4,135],[-op,-op,-.20,1,1,.25,-op,-op])
 w=curve([0,35,45,86,99,135],[0,0,1,1,1,1])
 trans=curve([0,32,35,38,40,47,57,68,72,78,83,87,91,96,100,103,108,135],np.array([[0,0,0],[0,0,0],[3,4,2],[9,11,8],[15,16,15],[38,31,61],[58,41,82],[76,42,60],[79,40,55],[78,43,66],[75,44,79],[72,44,70],[52,44,49],[12,35,35],[0,26,22],[-3,24,17],[-3,24,17],[-3,24,17]])/1e3)
 trans+=shift*np.ones(3)/1000
 delta=Rot.from_rotvec(w[:,None]*np.array(rot)*np.pi/180)
 wrist=delta.apply(x[:3]-p[0]-[0,-.054,0])+p[0]+[0,-.054,0]+trans
 ori=delta*Rot.from_rotvec(x[3:6])
 thumb=np.clip(x[6:]+f[:,None]*tau,L,U)
 z=np.c_[wrist,ori.as_rotvec(),thumb]
 a,b=pre['x'],pre['ids']
 z0=z[275].copy()
 z0[:3]+=np.array([0,-.005,.002])
 z1=z[253].copy()
 z1[:3]+=np.array([.003,-.015,.010])
 z2=z[1080].copy()
 z2[:3]+=np.array([.001,-.008,.002])
 z3=z[1110].copy()
 z3[:3]+=np.array([.001,-.020,.006])
 z[:301]=PchipInterpolator(np.r_[b[:8],25.3,27.5,29,30],np.vstack([a[:8],z1,z0,z[290],z[300]]))(t[:301])
 z[1050:]=PchipInterpolator(np.r_[105,108,111,b[12:]],np.vstack([z[1050],z2,z3,a[12:]]))(t[1050:])
 if free:
  for k in range(25,112):
   v=z[k*10].copy()
   g=h[k,tips[-2:]]
   for it in range(6):
    a0=setpose(v)
    mj.mj_comPos(m,d)
    J=np.vstack([jpos(a0[bi],ids[bi])[:,19:] for bi in tips[-2:]])
    reg=.017
    dz=np.linalg.solve(J.T@J+reg**2*np.eye(9),J.T@(g-a0[tips[-2:]]).ravel()+reg**2*(z[k*10,19:]-v[19:]))
    v[19:]=np.clip(v[19:]+.5*dz,L[13:],U[13:])
   z[k*10,19:]+=free*(v[19:]-z[k*10,19:])
  z[:,19:]=PchipInterpolator(t[::10],z[::10,19:])(t)
 return z
def test(args):
 i,n,free,seed=args
 z=lift(i,n,free=free)
 u=ff(z,.003,6)
 e,b,a=sim(u,seed=seed)
 print(' '.join([str([i,n,free,seed]),str(e[:,1:5].max(0).round(2)),str(e[:,1:5].argmax(0)),str(e[59,5:].round(1)),str(e[92,5:].round(1)),str(e[-1,5:].round(1))]))
 np.savez(f'l{i}.{n}.{free}.{seed}.npz',e=e,z=z,a=a,b=b)
if __name__=='__main__':
 with Pool(3) as pool:
  pool.map(test,[(i,n,f,s) for s in [-1,0,2,5] for i in [1,6] for n in [12,15] for f in [0,.8]],chunksize=1)

