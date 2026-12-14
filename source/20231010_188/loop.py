from cycle import *
def eval_error(run):
    batch=Path(Path('agent/log/'+run).read_text().splitlines()[0])
    frames=[]
    success=[]
    for seed in range(100,105):
        path=batch/'reports/scores'/f'seed-{seed}'
        success.append(json.loads((path/'metrics.json').read_text())['success'])
        a=np.load(path/'frame_metrics.npz')
        frames.append(np.c_[a['hand_keypoint_error_m']/.04,a['fingertip_error_m']/.03,a['object_surface_error_m']/.05,a['orientation_error_rad']*6/np.pi])
    return np.array(frames),success

def progress(id):
    errs,success=eval_error(id)
    val=errs.max(2)
    failed=(val>1).sum()
    score=(np.maximum(val-1,0)**2).sum()+.0001*failed
    print(id,sum(success),failed,round(score,5),[(j,round(v,3)) for j,v in enumerate(val.max(0)) if v>1][:24],flush=True)
    return score,all(success)

def step(src,dest,pass_id):
    a=np.load('corr'+src+'.npz')
    ps,u=get(src)
    mask=np.clip((a['prior']/[40,30,50,30]).max(1)-.966,0,.034)/.034
    z=a['z'].copy()
    z[:23]=0
    z[145:]=0
    z[129:,2]*=.45
    z[132:,:]*=.72
    z=np.clip(z,[-4,-4,-4,-8,-8,-8],[4,4,4,8,8,8])
    z=smooth(z*mask[:,None],.85,axis=0)*[.85,.56,.95,.45][pass_id%4]
    ps,u=apply_mod(ps,u,z)
    publish_input(dest,ps,u)
def loop(src,n,tag):
    best,done=progress(src)
    for i in range(n):
        if done:break
        dest=tag+str(i)
        step(src,dest,i)
        with (Path('agent/log')/('c'+dest)).open('w') as out:
            import contextlib
            with contextlib.redirect_stdout(out):
                test(dest)
        cost,done=progress(dest)
        if cost<best:
            src=dest
            best=cost
    print('selected',src,flush=True)
if __name__=='__main__':loop(sys.argv[1],int(sys.argv[2]),sys.argv[3])
