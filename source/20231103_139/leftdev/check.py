from tune import *
def evalall(v,name='test',write=False):
    tr=make2(v)
    init,act,sm=build(tr)
    init[3:7]/=norm(init[3:7])
    init[7:]=np.clip(init[7:],low,high)
    print('params',v.round(3))
    errs=[]
    for k in range(5):
        sim=Trial(k,init,act,cut=660)
        out=sim(act)
        np.save(f'{name}st{k}.npy',out)
        s=stats(out)
        print('max',k,s.max(0).round(2),s.argmax(0),np.where(np.any(s>[40,30,50,30],axis=1))[0])
        errs.append(s)
    s=np.stack(errs)
    print('worstmax',s.max((0,1)).round(2))
    if write:
        np.savez_compressed(f'{name}.npz',initial=init,targets=act)
        np.save(f'{name}param.npy',v)
if __name__=='__main__':
    evalall(np.load(sys.argv[1]+'.npy'),sys.argv[2],True)
