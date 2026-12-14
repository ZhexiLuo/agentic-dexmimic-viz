from anchor import *
from multiprocessing import Pool
import itertools
orig=wp.copy()
def design(a1=44,b1=45,wa=8,wb=20,l=4.5,r=5,stretch=3,height=12,roll=0,shift=0,smooth=1.35):
 kk=load(a1,b1,wa,wb)
 c=gf(interp([(36,0),(49,1),(109,1),(119,0)]),1.5)
 wp[:]=orig
 wp[:,2]+=gf(interp([(61,0),(69,1),(97,1),(107,0)])*height,2)
 wp[:]+=rot[:,:,0]*interp([(92,0),(110,shift),(125,shift),(134,0)])[:,None]
 for h in range(2):
  u=kk[h]
  X=Rot.from_euler('x',roll*c[:,None],degrees=True).as_matrix()
  u[:,:3]=np.einsum('kij,kj->ki',X,u[:,:3])
  u[:,0]+=(2*h-1)*stretch*c
  u[:,3:7]=quat(X@mat(u[:,3:7]))
 return make(kk,(l,r),smooth)
def trial(args):
 start,target,K=design(*args)
 R=test(start,target,K,False)
 err=R.max(0)[:6]
 out=' '.join(map(str,args))
 print(np.where(np.r_[(R[:,4]>45)|(R[:,5]>30),True])[0][0],out,'err',err.round().astype(int).tolist(),'roll',R[40:126:10,9].round().astype(int).tolist(),flush=True)
if __name__=='__main__':
 with Pool(8) as pool:pool.map(trial,[(i,j,8,20,l,r,s,12,roll,8) for i,j in [(44,45),(55,42),(50,45),(55,45)] for l,r in [(4,5),(5,4.5),(4,6)] for s in [-4,0,4,8] for roll in [0,-7]],chunksize=1)
