from check import *
if __name__=='__main__':
    ks=list(map(int,sys.argv[1]))
    ini=np.load(sys.argv[2]+'.npy')
    sigma=np.array([3,3,3,2,4,4,3,3,4,4,3,2,5,4,3,2,.06,.08,.08,.08,.25,.23])
    obj=make_obj(ks,make2)
    optimize(ini,sigma,obj,'tuned'+sys.argv[1],seed=316+ks[0],gen=15,batch=12)
