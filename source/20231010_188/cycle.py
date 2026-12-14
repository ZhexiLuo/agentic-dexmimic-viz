from place import *
import subprocess
import os

def publish_input(dest,ps,u,left_name='left2'):
    q=np.load(left_name+'.npz')['q']
    lc=feed(q)
    lc[:,7:]=np.clip(lc[:,7:],*m.actuator_ctrlrange[:22].T)
    np.savez('input'+dest,ps=ps,u=u)
    np.savez_compressed('plan'+dest,initial=np.r_[q[0],ps[0]],commands=np.c_[lc,u])
    shutil.copy('plan'+dest+'.npz','plan.npz')

def ninth():
    ps,u=get('e8')
    t=np.arange(161)
    z=np.zeros((161,6))
    z+=np.array([2.,0.,0.,-2.,2.,0.])[None,:]*(smoothstep((t-23)/5)*smoothstep((34-t)/5))[:,None]
    z+=np.array([1.5,1.5,3.,-6.,3.,0.])[None,:]*(smoothstep((t-115)/7)*smoothstep((127-t)/5))[:,None]
    z+=np.array([-4.,-3.,-4.,4.,4.,3.])[None,:]*(smoothstep((t-130)/5)*smoothstep((140-t)/3))[:,None]
    z+=np.array([-2.,1.,2.,12.,-14.,3.])[None,:]*(smoothstep((t-136)/4)*smoothstep((146-t)/4))[:,None]
    ps,u=apply_mod(ps,u,z)
    tt=np.arange(1601)/10
    time=tt-2.25*smoothstep((tt-134)/3)*smoothstep((150-tt)/7)
    u[:,7:]=PchipInterpolator(tt,u[:,7:])(time)
    return ps,u

def test(id):
    W=Path.cwd()
    log=W/'agent/log'
    with (log/id).open('w') as out:
        subprocess.run(['bash',str(W/'eval.sh'),os.environ['T'],str(W/'batches')],check=True,stdout=out,stderr=subprocess.STDOUT)
    stats(id)
    correct.optimize(id)

def shift(src,gain=.75,late=.55,sigma=.95):
    ps,u=get(src)
    a=np.load('corr'+src+'.npz')
    t=np.arange(161)
    val=(a['prior']/[40,30,50,30]).max(1)
    mask=np.clip((val-.94)/.06,0.,1.)
    z=np.clip(a['z'],[-6,-6,-6,-9,-10,-8],[6,6,6,9,10,8])
    z[:22]=0
    z[130:]*=late
    z[145:]=0
    z=smooth(z*mask[:,None],sigma,axis=0)*gain
    return apply_mod(ps,u,z)

def main():
    src,dest=sys.argv[1:3]
    if src=='new':ps,u=ninth()
    else:ps,u=shift(src,*map(float,sys.argv[3:]))
    publish_input(dest,ps,u)
    test(dest)

if __name__=='__main__':main()
