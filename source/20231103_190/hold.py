from check import *
def bias(g,force):
 x,op,cl=g
 fk(x)
 for j,f in zip(tips,force):
  buf=np.empty((3,m.nv))
  mj.mj_jacBody(m,d,buf,None,ids[j]+34)
  cl[6:]+=buf[:,46:].T@f/m.actuator_gainprm[22:,0]
 cl[6:]=cl[6:].clip(*m.actuator_ctrlrange[22:].T)
 return g
def config(index,k=0,lift=0,middle=0,xt=0):
 g=np.load(f'g{index}.npy')
 return bias(g,[[xt,k,lift],[0,-k,lift],[0,-middle,-middle]])
def path(g,off=(11,0,9),ang=(0,4,2),amp=.9):
 x,op,cl=g
 hand=plan(g)
 A=Rot.from_euler('z',-35,degrees=True)
 ori=(r*A.inv()).as_rotvec()
 for i in range(28,91):
  c=mix(i,[(28,0),(35,1),(79,1),(89,0)])
  delta=ori[i]*[.55,.8,.6]+np.deg2rad(ang)+np.deg2rad([0,0,13])
  R=Rot.from_rotvec(delta*c)*A
  pos=p[i].copy()
  pos[1]=amp*(pos[1]+33)-33
  pos[2]=.6*(pos[2]-842)+842
  pos+=off
  b=mix(i,[(28,0),(31,0),(35,1),(80,1),(89,0)])
  pos=b*pos+(1-b)*np.array([123,52,789])
  y=world(x,pos,R)
  if norm(y[3:6]-hand[1,27,3:6])>np.pi:
   y[3:6]*=1-2*np.pi/norm(y[3:6])
  hand[1,i,:6]=y[:6]
 hand[1,26:92,:6]=smooth(hand[1,26:92,:6],1.15,axis=0)
 return hand
def motion(g,**kw):
 qp,v,f=dynamics(path(g,**kw))
 out=command(qp,v,f)
 return qp,out
def calc(i,args,**kw):
 g=config(*args)
 qp,out=motion(g,**kw)
 l=forward(qp,out)
 np.save(f'h{i}.npy',l)
 e=errors(l,False)
 print(i,args,'mid',e[34:80].max(0).round().astype(int),'early',e[:34].max(0).round().astype(int),'rot',np.round((rd(l[35:80])*r[35:80].inv()).as_rotvec(degrees=True).mean(0)).astype(int))
if __name__=='__main__':
 for i,args in enumerate([(0,),(0,2,2,2),(0,4,3,2),(1,2,2,1),(2,3,2,1),(3,3,2,1),(3,0,2,1),(4,3,2,1),(0,1,4,2),(0,3,4,0),(0,5,1,1),(0,0,2,2)]):
  calc(i,args)
