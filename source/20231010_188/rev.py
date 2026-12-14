from correct import *
import shutil
def revise(run,next_id,source=None,sigma=1.15,gain=1):
 if source is None:
  ps,u,obj=commands(11)
  np.savez('inpute2',ps=ps,u=u)
  shutil.copy('plan.npz','plane2.npz')
 else:
  dat=np.load('input'+source+'.npz')
  ps,u=dat['ps'],dat['u']
 t=np.arange(161)
 z=np.load('corr'+run+'.npz')['z']
 mask=smoothstep((t-21)/4)*smoothstep((145-t)/4)
 z=smooth(z*mask[:,None],sigma,axis=0)*gain
 z[:20]=0
 if run=='e2':
  z[129:142]*=np.array([.85,.8,.43,.68,.62,.7])
  z[129:142]=smooth(z[129:142],1,axis=0)
  z[130:141,2]+=np.array([1,3,6,8,10,10,10,9,7,5,2])
 adj=apply_corr(ps,z)
 v=u.copy()
 v[:,:3]+=feed(adj)[:,:3]-feed(ps)[:,:3]
 v[:,3:7]=(rot(feed(adj))*rot(feed(ps)).inv()*rot(u)).as_quat(scalar_first=True)
 np.savez('input'+next_id,ps=adj,u=v)
 pack(adj,v)
 shutil.copy('plan.npz','plan'+next_id+'.npz')
if __name__=='__main__':
 revise(*sys.argv[1:])
