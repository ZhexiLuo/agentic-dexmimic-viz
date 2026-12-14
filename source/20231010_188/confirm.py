from cycle import *
def confirm(candidate,id):
    a=np.load(f'best{candidate}.npz')
    ps,u=a['ps'],a['u']
    assert np.isfinite(u).all()
    assert np.max(abs(np.linalg.norm(u[:,3:7],axis=1)-1))<1e-8
    np.testing.assert_allclose(u[:1250],get('b1')[1][:1250])
    print('predicted',a['err'].max((0,1)))
    publish_input(id,ps,u)
    test(id)
if __name__=='__main__':confirm(*sys.argv[1:])
