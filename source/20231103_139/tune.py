from full import *
def fix(xs,angle=17,offset=(0,0,0),opening=(0,0,0),early=0,thumb=0,clear=0):
 for i,c in enumerate(curve([(69,0),(74,.54),(78,1),(81,.9),(86,0)])):
  if c==0:continue
  a=rot(xs[i,3:7])*rot(g[3:7]).inv()
  b=a*Rot.from_rotvec([0,c*np.deg2rad(angle),0])
  pivot=g[:3]-np.array([-.016,-.008,-.010])
  xs[i,:3]+=b.apply(pivot)-a.apply(pivot)+c*np.array(offset)*.001
  xs[i,3:7]=quat(b*rot(g[3:7]))
 xs[:,:3]+=curve([(19,0),(23,1),(26,0)])[:,None]*np.array(opening)*.001
 xs[:,7]+=curve([(19,0),(23,1),(26,0)])*thumb
 xs[:,0]+=curve([(40,0),(48,1),(70,1),(75,0)])*clear*.001
 xs[:,2]+=curve([(29,0),(32,1),(35,0)])*early*.001
def run(param={},opt={},pr=0):
 fs,xs,u=right(**param,change=lambda x:fix(x,**opt))
 err,arr=play(fs,xs,u,pr,False,131,startrest=False)
 print(param,opt,err.max(0).round(1),err.argmax(0),'tip',[(i,round(e,1)) for i,e in enumerate(err[:,3]) if e>27][:18])
 return xs,u,err,arr
if __name__=='__main__':
 for opt in [{},{'angle':14,'offset':(5,2,0)},{'angle':20,'offset':(7,1,-3)}]:
  run({},opt)
