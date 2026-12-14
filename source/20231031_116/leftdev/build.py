from sim import *
from multiprocessing import Pool
X=np.load('pinch.npy')
pre=dict(np.load('approach.npz'))
def solve(args):
 i,a,b,c=args
 tgt={63:[10,a,c],73:[-12,b,15],83:[-12,b,-7]}
 x=X.copy()
 x=opt(grip+p[0],x,tgt,it=50,margin=.0012)
 np.save(f'g{i}.npy',x)
 setup(x)
 print(i,[(j,((d.geom_xpos[j]-p[0])*1000).round().astype(int).tolist()) for j in tgt],[(tuple(c.geom.tolist()),round(c.dist*1000,2)) for c in d.contact if max(c.geom)>=52][:6])
def plan(x,n=12,shift=np.zeros(3),drift=np.zeros(3),rot=np.zeros(3),on=32,off=103,op=.62,sw=.5,lead=.006,high=0,extra=0):
 tau=preload(x,n)
 tau[5:9]*=sw*2
 tau[9:13]*=2-2*sw
 t=np.arange(1351)/10
 def curve(keys,vals):return PchipInterpolator(keys,vals)(t)
 f=curve([0,on-4,on-1,on+3,off-3,off+1,off+4,135],[-op,-op,-.20,1,1,.25,-op,-op])
 w=curve([0,35,45,86,99,135],[0,0,1,1,1,1])
 trans=curve([0,35,39,47,57,68,81,87,96,100,135],np.array([[0,0,0],[0,0,0],[4,3,6],[25,21,54],[49,34,70],[69,35,50],[69,36,61],[62,36,58],[1,21,27],[-4,16,15],[-4,16,15]])/1e3)
 trans+=shift/1000+w[:,None]*drift/1000
 trans[:,2]+=high/1000*curve([0,35,45,92,100,135],[0,0,1,1,0,0])
 trans[:,2]+=extra/1000*curve([0,85,100,135],[0,0,1,1])
 delta=Rot.from_rotvec(w[:,None]*rot*np.pi/180)
 wrist=delta.apply(x[:3]-p[0]-[0,-.054,0])+p[0]+[0,-.054,0]+trans
 ori=delta*Rot.from_rotvec(x[3:6])
 thumb=np.clip(x[6:]+f[:,None]*tau,L,U)
 z=np.c_[wrist,ori.as_rotvec(),thumb]
 a,b=pre['x'],pre['ids']
 z0=z[275].copy()
 z0[:3]+=np.array([0,-.006,.002])
 z1=z[253].copy()
 z1[:3]+=np.array([.002,-.017,.009])
 z2=z[1110].copy()
 z2[:3]+=np.array([.005,-.014,.001])
 z3=z[1130].copy()
 z3[:3]+=np.array([.006,-.033,.006])
 z[:301]=PchipInterpolator(np.r_[b[:8],25.3,27.5,29,30],np.vstack([a[:8],z1,z0,z[290],z[300]]))(t[:301])
 z[1080:]=PchipInterpolator(np.r_[108,111,113,b[12:]],np.vstack([z[1080],z2,z3,a[12:]]))(t[1080:])
 return ff(z,lead=lead,sigma=6)
def stats(par):
 i,seed=par
 u=plan(np.load(f'g{i}.npy'))
 e,z,a=sim(u,seed=seed)
 print(i,seed,e[:,1:5].max(0).round(2),e[:,1:5].argmax(0),e[59,5:].round(1),e[92,5:].round(1),e[-1,5:].round(1))
 np.savez(f's{i}.{seed}.npz',e=e,z=z,a=a)
if __name__=='__main__':
 pars=[(i,a,b,c) for i,(a,b,c) in enumerate([(-56,-56,3),(-54,-56,4),(-57,-54,4),(-55,-55,5.1),(-56,-56,5.2),(-58,-57,1),(-55,-57,1),(-55,-55,1),(-54,-54,3),(-55,-56,7),(-56,-55,6),(-57,-56,4)])]
 with Pool(3) as pool:
  pool.map(solve,pars)
  pool.map(stats,[(i,s) for s in [-1,2,5] for i in range(len(pars))],chunksize=1)
