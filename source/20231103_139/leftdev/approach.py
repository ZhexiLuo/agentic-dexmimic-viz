from adapt import *
def metrics(out):
    s=stats(out)
    dif=out[45:71,7]-p[45:71,0]
    vals=np.r_[s[:70].max(0),dif.min()*1000,dif.mean()*1000,dif.max()*1000]
    return vals
def shift_track(param):
    tr=rev(mode=1,dx=2,dz=-4)
    a,b,c,d,e,f=param
    val=curve([(18,[0,0,0]),(23,[a*.5,b*.5,c*.5]),(27,[a,b,c]),(33,[a,b,c]),(37,[d,e,f]),(42,[0,0,0])])
    tr[:,:3]+=rr.apply(val*.001)
    return tr
def run_entry():
    x,a,sm=build(shift_track(np.zeros(6)))
    trials=[Trial(i,x,a,cut=125) for i in [2,0,1,3,4]]
    rng=np.random.default_rng(382)
    good=[]
    for param in [*[[a,0,c,0,0,0] for a in [-2,-4,1,2] for c in [-1,0,-3,2]],*rng.uniform([-6,-4,-4,-3,-4,-4],[3,3,1,4,3,4],(75,6))]:
        tr=shift_track(param)
        _,a,sm=build(tr)
        vals=[]
        outs=[]
        for trial in trials:
            out=trial(a,last=71)
            met=metrics(out)
            vals.append(met)
            outs.append(out)
            if met[6]>10 or met[1]>=29.4 or met[2]>35:break
        print(np.array(param).round(2).tolist(),len(vals),np.round(vals[0],1),np.rint(np.mean(vals,axis=0)[4:]))
        if len(vals)==5 and np.array(vals)[:,6].max()<10:
            print('WIN',param,np.round(vals,2))
            np.save('shift.npy',param)
            x[3:7]/=norm(x[3:7])
            x[7:]=np.clip(x[7:],low,high)
            np.savez_compressed('candidate.npz',initial=x,targets=a)
            break
if __name__=='__main__':run_entry()
