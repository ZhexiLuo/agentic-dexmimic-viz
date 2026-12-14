from base import *
g=np.load('g16.npy')
g=bias(g,[[0,3,0],[0,-1.5,0],[0,-1.5,0]])
hand=widepath(g,offset=(15,1,18),ang=(-4,1,2))
t=np.arange(105)
for i in range(15,25):
 x=hand[1,i]
 a=fk(x)
 a[4,2]+=np.interp(i,[15,18,20,22,24],[0,9,15,11,0])
 buf=np.empty((3,m.nv))
 for _ in range(6):
  v=fk(x)
  mj.mj_jacBody(m,d,buf,None,ids[4]+34)
  J=buf[:,46:51]*1000
  x[6:11]+=np.linalg.lstsq(J,a[4]-v[4],rcond=.05)[0]
  x[6:11]=x[6:11].clip(*m.actuator_ctrlrange[22:27].T)
hand[1,14:26,6:11]=smooth(hand[1,14:26,6:11],.65,axis=0)
hand[1,:,0]+=np.interp(t,[14,18,22,25],[0,6,8,0])
hand[1,:,1]+=np.interp(t,[14,18,22,25,39,44,47,59,62,64,67,69,72,77,80],[0,6,9,0,0,4,0,0,9,0,6,6,0,4,0])
hand[1,:,2]+=np.interp(t,[14,18,20,23,25,27,30,33,36,79,82,85,88,92],[0,-7,-5,0,0,3,6,6,0,0,6,10,6,0])
np.save(Path(os.environ['L'])/'poses.npy',hand)
qp,v,f=dynamics(hand)
out=command(qp,v,f)
np.savez('motion.npz',initial=qp[0,14:].reshape(2,29),actions=out,goal=qp[:,14:].reshape(-1,2,29))
errors(forward(qp,out),True,qp)
