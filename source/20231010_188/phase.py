from correct import *
from rev import shutil
def hand_clearance():
 l=np.load('left.npz')['q']
 t=np.arange(1601)/10
 w=smoothstep((t-13)/9)*smoothstep((39-t)/7)
 l[:,:3]+=w[:,None]*np.array([-.013,-.016,.001])
 return l
def save(id,ps,u):
 l=hand_clearance()
 lc=feed(l)
 lc[:,7:]=np.clip(lc[:,7:],*m.actuator_ctrlrange[:22].T)
 np.savez('input'+id,ps=ps,u=u)
 np.savez_compressed('plan'+id,initial=np.r_[l[0],ps[0]],commands=np.c_[lc,u])
 shutil.copy('plan'+id+'.npz','plan.npz')
def apply_mod(ps,u,z):
 adj=apply_corr(ps,z)
 v=u.copy()
 v[:,:3]+=feed(adj)[:,:3]-feed(ps)[:,:3]
 v[:,3:7]=(rot(feed(adj))*rot(feed(ps)).inv()*rot(u)).as_quat(scalar_first=True)
 return adj,v
def fourth():
 dat=np.load('inpute2.npz')
 ps,u=dat['ps'],dat['u']
 t=np.arange(161)
 z=np.load('corre2.npz')['z'].copy()
 z[:34,:3]*=.2
 z[:34,3:]*=.35
 mask=smoothstep((t-21)/6)*smoothstep((129-t)/5)
 z=smooth(z*mask[:,None],1.6,axis=0)*.72
 z[:20]=0
 late=np.array([
 [120,0,0,0,0,0,0],
 [124,3,-1,3,0,0,0],
 [127,6,-2,9,0,-3,4],
 [130,4,-3,13,4,-7,7],
 [132,0,-3,11,8,-13,5],
 [134,-6,-5,8,11,-18,4],
 [136,-9,-7,5,10,-20,3],
 [138,-9,-4,1,7,-13,1],
 [141,-4,-1,0,4,-5,0],
 [145,0,0,0,0,0,0]])
 z[120:146]+=CubicSpline(late[:,0],late[:,1:],bc_type='clamped')(t[120:146])
 ps,u=apply_mod(ps,u,z)
 return ps,u
if __name__=='__main__':
 ps,u=fourth()
 save('e4',ps,u)
 s=sim(ps[0],u)
 np.save('sim4',s)
 diagnose(s,ps[::10])
