from finish import *
def run():
    q=np.load(base/'exit3.npz')['q']
    direction=np.array([.924,-.086,-.373])
    for i,dx in enumerate([.011,.010,.012,.013,.0095], start=5):
        cur=q.copy()
        cur[:,29:32]+=(ramp(87,94)*ramp(100,97))[:,None]*direction*dx
        name=f'combine{i}'
        attempt(cur,name)
        if official(f'joint{i}',name)==5:
            print('passed',f'joint{i}',flush=True)
            break
if __name__=='__main__':run()
