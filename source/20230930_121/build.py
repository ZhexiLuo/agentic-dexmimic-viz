from trial import *
def build():
 x=np.load('hold.npy')
 reach=np.load('reach.npz')
 right=path(x,tilt=.94)
 right[:31]=reach['a']
 right[142:]=reach['b']
 z,u=sample(right,1.25)
 t=np.arange(len(z))/10
 w=smoothstep((t-28)/6)*smoothstep((144-t)/6)
 u[:,7:]+=w[:,None]*squeeze(x,9)
 u[:,2]+=.005*w
 u[:,3:7]=quat(Rot.from_rotvec(w[:,None]*[.010,.004,0])*rot(u[:,3:7]))
 left=np.load('left.npy')
 print('sign',np.min((left[:-1,3:7]*left[1:,3:7]).sum(1)))
 for i in range(1,len(left)):
  if left[i,3:7]@left[i-1,3:7]<0:left[i,3:7]*=-1
 lz,lu=sample(left,1.15)
 init=np.r_[lz[0],z[0]]
 for j in (7,36):init[j:j+22]=np.clip(init[j:j+22],*m.jnt_range[-22:].T)
 np.savez_compressed('plan.npz',initial=init,targets=np.c_[lu,u])
 return z,u
if __name__=='__main__':
 z,u=build()
 simulate(z,u,0,197,3)
