from hold import *
def wide(center=9,spread=16,z=-10,y=32,k=4,dx=0,bend=0):
 setup()
 t=gr[33:78].mean(0)
 t[:,0]-=5
 t[tips]=[[center,-y,z],[center-spread+dx,y,z],[center+spread+dx,y-1,z],[center+47,22,-6],[center+68,30,7]]
 t[tips[:3]-1]=[[center+10,-40,z+23],[center-spread-8,40,z+22],[center+spread-4,40,z+22]]
 t[:,2]+=400
 w=np.ones(21)
 w[tips]=[11,11,11,4,4]
 w[tips[:3]-1]=2
 x=solve(t,w=w,n=50)
 x=solve(t,x=x,w=w,pen=20,n=80)
 def squeeze(amt):
  pts=fk(x)
  pts[tips[:3],1]+=np.array([1,-1,-1])*amt
  pts[tips[:3],2]-=amt*bend
  weights=np.ones(21)
  weights[tips]=[10,10,10,3,3]
  a=solve(pts,x=x,w=weights,n=30,reg=8)
  return a
 op=squeeze(-10)
 cl=x.copy()
 return bias(np.array([x,op,cl]),[[0,k,0],[0,-k*.5,0],[0,-k*.5,0]])
def widepath(g,offset=(14,-7,19),ang=(-3,2,0),amp=.95,close=25):
 x,op,cl=g
 hand=plan(g)
 A=Rot.from_euler('z',-35,degrees=True)
 ori=(r*A.inv()).as_rotvec()
 for i in range(15,101):
  c=mix(i,[(31,0),(35,1),(80,1),(87,0)])
  delta=ori[i]*[.7,.92,.8]+np.deg2rad(ang)+np.deg2rad([0,0,7])
  R=Rot.from_rotvec(delta*c)*A
  pos=p[i].copy()
  pos[1]=amp*(pos[1]+33)-33
  pos+=offset
  pos=c*pos+(1-c)*np.array([123,52,786])
  pos[2]+=mix(i,[(15,25),(19,35),(22,22),(25,0),(31,0),(87,0),(90,9),(96,30)])
  y=world(x,pos,R)
  if norm(y[3:6]-hand[1,15,3:6])>np.pi:
   y[3:6]*=1-2*np.pi/norm(y[3:6])
  b=mix(i,[(close,0),(29,1),(86,1),(90,0)])
  y[6:]=op[6:]*(1-b)+cl[6:]*b
  a=mix(i,[(15,0),(22,1),(94,1),(100,0)])
  orig=np.load('free.npy')[1,i if i<22 else max(i,96)]
  y=orig+(y-orig)*a
  y[:3]+=A.apply([mix(i,[(15,0),(19,10),(25,0)]),mix(i,[(15,0),(18,19),(22,0),(25,0)]),mix(i,[(15,0),(17,14),(19,18),(22,0)])])
  hand[1,i]=y
 hand[1]=smooth(hand[1],1.05,axis=0)
 return hand
def run(g,**kw):
 qp,v,f=dynamics(widepath(g,**kw))
 out=command(qp,v,f)
 return qp,out
if __name__=='__main__':
 for i,params in enumerate([(9,16,-10,32,4),(12,14,-13,31,6),(6,14,-11,31,6),(4,17,-14,31,7),(10,14,-8,31,7),(12,14,-15,30,9),(6,13,-14,30,10),(0,15,-9,32,5)],15):
  g=wide(*params)
  np.save(f'g{i}.npy',g)
  print(i,((fk(g[0])[tips]-[0,0,400]).round().astype(int)).tolist())
  qp,out=run(g)
  l=forward(qp,out)
  np.save(f'h{i}.npy',l)
  e=errors(l,False)
  print(i,'mid',e[35:80].max(0).round().astype(int),'early',e[:35].max(0).round().astype(int),'rot',np.round((rd(l[35:80])*r[35:80].inv()).as_rotvec(degrees=True).mean(0)).astype(int))
